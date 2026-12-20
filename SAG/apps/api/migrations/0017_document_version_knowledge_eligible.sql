-- Wave 3.5 (W35-01): First-class knowledge_eligible boolean contract on document_versions
-- with fail-closed schema default (FALSE), deterministic one-time backfill for pre-0017 rows,
-- and partial index for authorized ready-version retrieval.
-- Dual-dialect compatible with SAG ORM (PostgreSQL 16 + SQLite via core/db.py).
-- 100% idempotent (safe to run before or after SQLAlchemy Base.metadata.create_all).
--
-- MANUAL ROLLBACK SQL (run ONLY after rolling back dependent application code and obtaining owner approval):
--   BEGIN;
--   DROP INDEX IF EXISTS idx_dv_eligible_ready;
--   ALTER TABLE document_versions DROP COLUMN IF EXISTS knowledge_eligible;
--   COMMIT;
BEGIN;

DO $$
DECLARE
    col_existed BOOLEAN;
BEGIN
    IF to_regclass('document_versions') IS NOT NULL THEN
        SELECT EXISTS (
            SELECT 1
            FROM information_schema.columns
            WHERE table_schema = current_schema()
              AND table_name = 'document_versions'
              AND column_name = 'knowledge_eligible'
        ) INTO col_existed;

        IF NOT col_existed THEN
            ALTER TABLE document_versions
                ADD COLUMN knowledge_eligible BOOLEAN NOT NULL DEFAULT FALSE;

            -- Deterministic one-time backfill for pre-0017 rows:
            --   TRUE  only for active documents with non-ineligible version/search status,
            --         authority_tier IS NULL (legacy pre-0015 approved docs) OR IN (1, 2, 3),
            --         and zero ineligible scope_tags_json markers (task_note, work_note, draft,
            --         pending_review, changes_requested, rejected, archived, revoked, unapproved, ineligible),
            --         and logical_source_id not prefixed with continuum:work_note:/continuum:task_note:.
            --   FALSE for Tier 4, task notes, drafts, pending/changes_requested, rejected, archived,
            --         revoked, failed, or inactive documents.
            UPDATE document_versions dv
            SET knowledge_eligible = (
                COALESCE(UPPER(dv.status), '') NOT IN (
                    'DRAFT',
                    'PENDING_REVIEW',
                    'CHANGES_REQUESTED',
                    'REJECTED',
                    'ARCHIVED',
                    'REVOKED',
                    'FAILED'
                )
                AND COALESCE(UPPER(dv.search_status), '') NOT IN (
                    'REVOKED',
                    'FAILED',
                    'INDEX_FAILED'
                )
                AND (dv.authority_tier IS NULL OR dv.authority_tier IN (1, 2, 3))
                AND COALESCE(
                    REPLACE(REPLACE(LOWER(dv.scope_tags_json::text), '-', '_'), ' ', '_'),
                    ''
                ) !~ '(task_note|work_note|draft|pending_review|changes_requested|rejected|archived|revoked|unapproved|ineligible)'
                AND EXISTS (
                    SELECT 1
                    FROM documents d
                    WHERE d.id = dv.document_id
                      AND d.is_active = TRUE
                      AND COALESCE(LOWER(d.logical_source_id), '') NOT LIKE 'continuum:work_note:%'
                      AND COALESCE(LOWER(d.logical_source_id), '') NOT LIKE 'continuum:task_note:%'
                )
            );
        END IF;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_dv_eligible_ready
    ON document_versions (document_id, search_status, valid_to)
    WHERE knowledge_eligible = TRUE AND status != 'REVOKED';

COMMIT;
