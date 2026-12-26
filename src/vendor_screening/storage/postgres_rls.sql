-- Production PostgreSQL schema with Row-Level Security (RLS),
-- composite tenant foreign keys, transactional outbox, and append-only audit triggers.
-- Safe to run again after an upgrade. Run it as the table owner. The service itself must connect
-- as a different role that is not a superuser and has no BYPASSRLS.

CREATE TABLE IF NOT EXISTS screenings (
    screening_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    vendor_ref TEXT NOT NULL,
    pack_version TEXT NOT NULL,
    run_status TEXT NOT NULL,
    outcome TEXT,
    reasons_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    secondary_reasons_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    risk_tier TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    trigger TEXT NOT NULL,
    mode TEXT NOT NULL,
    valid_until TIMESTAMPTZ,
    decided_by TEXT,
    expiry_days INTEGER,
    decision_input_json JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at TIMESTAMPTZ,
    PRIMARY KEY (tenant_id, screening_id)
);

ALTER TABLE screenings ADD COLUMN IF NOT EXISTS expiry_days INTEGER;
ALTER TABLE screenings ADD COLUMN IF NOT EXISTS decision_input_json JSONB;
CREATE INDEX IF NOT EXISTS ix_screenings_tenant_vendor ON screenings (tenant_id, vendor_ref);

CREATE TABLE IF NOT EXISTS evidence (
    evidence_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    screening_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    source TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    storage_uri TEXT NOT NULL,
    retrieved_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (tenant_id, screening_id, evidence_id),
    FOREIGN KEY (tenant_id, screening_id) REFERENCES screenings (tenant_id, screening_id)
);

CREATE TABLE IF NOT EXISTS answers (
    answer_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    screening_id TEXT NOT NULL,
    evidence_id TEXT NOT NULL,
    question_id TEXT NOT NULL,
    question_version INTEGER NOT NULL,
    provider TEXT NOT NULL,
    model_version TEXT NOT NULL,
    profile_id TEXT,
    probabilities_json JSONB NOT NULL,
    failed_reason TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, answer_id),
    FOREIGN KEY (tenant_id, screening_id) REFERENCES screenings (tenant_id, screening_id)
);

CREATE TABLE IF NOT EXISTS calibration_profiles (
    profile_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    model_version TEXT NOT NULL,
    question_set TEXT NOT NULL,
    question_set_hash TEXT,
    language TEXT NOT NULL,
    questions_per_request INTEGER,
    thresholds_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    test_results_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_by TEXT,
    approved_by TEXT,
    approved_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, profile_id)
);

CREATE TABLE IF NOT EXISTS reviews (
    review_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    screening_id TEXT NOT NULL,
    vendor_ref TEXT NOT NULL,
    status TEXT NOT NULL,
    assigned_to TEXT,
    decision TEXT,
    decided_by TEXT,
    notes TEXT,
    due_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    decided_at TIMESTAMPTZ,
    PRIMARY KEY (tenant_id, review_id),
    FOREIGN KEY (tenant_id, screening_id) REFERENCES screenings (tenant_id, screening_id)
);

CREATE TABLE IF NOT EXISTS vendor_clearances (
    tenant_id TEXT NOT NULL,
    vendor_ref TEXT NOT NULL,
    allowed BOOLEAN NOT NULL DEFAULT FALSE,
    status TEXT NOT NULL,
    reasons_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    screening_id TEXT NOT NULL,
    valid_until TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, vendor_ref)
);

CREATE TABLE IF NOT EXISTS idempotency_keys (
    tenant_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    screening_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, idempotency_key)
);

CREATE TABLE IF NOT EXISTS outbox_events (
    event_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload_json JSONB NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    delivered_at TIMESTAMPTZ,
    PRIMARY KEY (tenant_id, event_id)
);

CREATE TABLE IF NOT EXISTS audit_events (
    audit_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    action TEXT NOT NULL,
    actor TEXT NOT NULL,
    details_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, audit_id)
);

-- Enforce Row-Level Security on every table via session variable app.tenant_id
DO $$
DECLARE
    tbl TEXT;
BEGIN
    FOREACH tbl IN ARRAY ARRAY[
        'screenings',
        'evidence',
        'answers',
        'calibration_profiles',
        'reviews',
        'vendor_clearances',
        'idempotency_keys',
        'outbox_events',
        'audit_events'
    ]
    LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', tbl);
        EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY', tbl);
        EXECUTE format('DROP POLICY IF EXISTS tenant_isolation_%I ON %I', tbl, tbl);
        EXECUTE format(
            'CREATE POLICY tenant_isolation_%I ON %I USING (tenant_id = current_setting(''app.tenant_id'', true)) WITH CHECK (tenant_id = current_setting(''app.tenant_id'', true))',
            tbl, tbl
        );
    END LOOP;
END $$;

-- Recovery and webhook delivery must find work before they know its tenant. They may read these two
-- tables across tenants, and must then act as one tenant to change anything.
DROP POLICY IF EXISTS maintenance_read_screenings ON screenings;
CREATE POLICY maintenance_read_screenings ON screenings
    FOR SELECT USING (current_setting('app.maintenance', true) = 'on');
DROP POLICY IF EXISTS maintenance_read_outbox_events ON outbox_events;
CREATE POLICY maintenance_read_outbox_events ON outbox_events
    FOR SELECT USING (current_setting('app.maintenance', true) = 'on');

-- Enforce append-only immutability on evidence, answers, and audit_events
CREATE OR REPLACE FUNCTION reject_audit_mutation() RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'Table % is append-only until retention expiry', TG_TABLE_NAME;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE TRIGGER trg_evidence_append_only
    BEFORE UPDATE OR DELETE ON evidence
    FOR EACH ROW EXECUTE FUNCTION reject_audit_mutation();

CREATE OR REPLACE TRIGGER trg_answers_append_only
    BEFORE UPDATE OR DELETE ON answers
    FOR EACH ROW EXECUTE FUNCTION reject_audit_mutation();

CREATE OR REPLACE TRIGGER trg_audit_events_append_only
    BEFORE UPDATE OR DELETE ON audit_events
    FOR EACH ROW EXECUTE FUNCTION reject_audit_mutation();
