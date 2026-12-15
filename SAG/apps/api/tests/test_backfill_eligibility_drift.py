from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from sqlalchemy.dialects import postgresql


@pytest.fixture
def backfill(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import backfill_knowledge_eligible

    return backfill_knowledge_eligible


def result(rows):
    response = MagicMock()
    response.all.return_value = rows
    return response


@pytest.mark.parametrize("dry_run", [False, True])
async def test_clean_batches_release_locks_before_next_page(backfill, dry_run):
    session = AsyncMock()
    session.bind = SimpleNamespace(dialect=postgresql.dialect())
    doc = SimpleNamespace(project_id="demo")
    commits_at_read = []

    def fetch(stmt):
        commits_at_read.append(session.commit.await_count)
        sql = str(stmt.compile(dialect=session.bind.dialect))
        assert ("FOR UPDATE OF document_versions" in sql) == (not dry_run)
        if len(commits_at_read) > 2:
            return result([])
        version = SimpleNamespace(
            id=str(len(commits_at_read)),
            knowledge_eligible=False,
            metadata_json={"knowledge_eligible_source": "explicit_false"},
        )
        return result([(version, doc)])

    session.execute.side_effect = fetch
    summary = await backfill.backfill_pg_knowledge_eligible(session, dry_run=dry_run, batch_size=1)
    assert summary.rows_updated == 0
    assert commits_at_read == ([0, 0, 0] if dry_run else [0, 1, 2])


@pytest.mark.parametrize(
    ("scenario", "expected_sync"),
    [
        ("matching", True),
        ("missing", False),
        ("extra", False),
        ("duplicate", False),
        ("swapped", False),
        ("missing_schema", False),
        ("missing_unit_id", False),
        ("missing_payload", False),
    ],
)
async def test_drift_requires_exact_unit_version_pairs_and_index(backfill, scenario, expected_sync):
    session = AsyncMock()
    session.execute.side_effect = [
        result([(v, True, 2, "SEARCH_READY", True) for v in ("v1", "v2")]),
        result([("u1", "v1"), ("u2", "v2")]),
    ]
    pairs = [("u1", "v1"), ("u2", "v2")]
    if scenario == "missing":
        pairs.pop()
    elif scenario == "extra":
        pairs.append(("u3", "v1"))
    elif scenario == "duplicate":
        pairs.append(pairs[0])
    elif scenario == "swapped":
        pairs = [("u1", "v2"), ("u2", "v1")]
    elif scenario == "missing_unit_id":
        pairs.append(("", "v1"))
    points = [
        {"payload": {"search_unit_id": uid, "document_version_id": vid, "knowledge_eligible": True, "authority_tier": 2}}
        for uid, vid in pairs
    ]
    if scenario == "missing_payload":
        points.append({})
    points.append({"payload": {"_collection_meta": True}})

    def respond(request):
        if request.method == "GET":
            schema = {"payload_schema": {"knowledge_eligible": {"data_type": "bool"}}}
            return httpx.Response(200, json={"result": {} if scenario == "missing_schema" else schema})
        return httpx.Response(200, json={"result": {"points": points}})

    async with httpx.AsyncClient(base_url="https://test.invalid", transport=httpx.MockTransport(respond)) as client:
        (report,) = await backfill.check_pg_qdrant_eligibility_drift(session, client, project_ids=["demo"])
    assert report.in_sync is expected_sync
    assert report.qdrant_index_verified is (scenario != "missing_schema")
