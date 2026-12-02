-- Propagation Engine v2: lean non-TOAST entity/sparse posting columns on knowledge_units
-- and typed_entity_links table for directed multi-data causal/impact/authority traversal.
-- Dual-dialect compatible with SAG ORM (PostgreSQL 16 + SQLite via core/db.py).
-- 100% idempotent (safe to run before or after SQLAlchemy Base.metadata.create_all).
BEGIN;

DO $$
BEGIN
    IF to_regclass('knowledge_units') IS NOT NULL THEN
        ALTER TABLE knowledge_units ADD COLUMN IF NOT EXISTS entity_index_json JSON;
        ALTER TABLE knowledge_units ADD COLUMN IF NOT EXISTS sparse_index_json JSON;

        UPDATE knowledge_units
        SET entity_index_json = COALESCE(entity_index_json, features_json->'entities'),
            sparse_index_json = COALESCE(sparse_index_json, features_json->'sparse')
        WHERE entity_index_json IS NULL OR sparse_index_json IS NULL;
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS typed_entity_links (
    id VARCHAR(36) PRIMARY KEY,
    tenant_id VARCHAR(64) NOT NULL,
    project_id VARCHAR(64) NOT NULL,
    security_partition_id VARCHAR(64) NOT NULL,
    source_kind VARCHAR(32) NOT NULL,
    source_ref_id VARCHAR(128) NOT NULL,
    target_kind VARCHAR(32) NOT NULL,
    target_ref_id VARCHAR(128) NOT NULL,
    edge_type VARCHAR(32) NOT NULL,
    weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    occurred_at TIMESTAMP WITH TIME ZONE,
    valid_from TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    valid_to TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT '9999-12-31 23:59:59+00',
    metadata_json JSON NOT NULL DEFAULT '{}',
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_typed_links_scope_edge UNIQUE (
        tenant_id,
        project_id,
        security_partition_id,
        source_kind,
        source_ref_id,
        target_kind,
        target_ref_id,
        edge_type
    ),
    CONSTRAINT ck_typed_links_weight_positive CHECK (weight > 0.0 AND weight <= 10.0)
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_typed_links_scope_edge
    ON typed_entity_links (
        tenant_id,
        project_id,
        security_partition_id,
        source_kind,
        source_ref_id,
        target_kind,
        target_ref_id,
        edge_type
    );
CREATE INDEX IF NOT EXISTS idx_typed_links_scope_type
    ON typed_entity_links (tenant_id, project_id, security_partition_id, edge_type);
CREATE INDEX IF NOT EXISTS idx_typed_links_source
    ON typed_entity_links (project_id, source_ref_id);
CREATE INDEX IF NOT EXISTS idx_typed_links_target
    ON typed_entity_links (project_id, target_ref_id);

COMMIT;
