-- Non-destructive, idempotent Supabase RLS & Data API hardening script.
--
-- Security scope:
--   * Enables Row Level Security (RLS) and revokes unused `anon` / `authenticated`
--     Data API privileges on all application and LangGraph checkpoint tables
--     that exist in `public`.
--   * Safe to re-run: checks `to_regclass('public.<table>')` and `pg_roles`
--     before altering or revoking, with zero DROP/TRUNCATE/DELETE statements.
--   * Note: This locks down Supabase's public Data API surface (`anon` and
--     `authenticated`). The pooler/owner role behind `DATABASE_URL` typically
--     bypasses RLS unless paired with a separate non-owner role +
--     `FORCE ROW LEVEL SECURITY` + `set_config` tenant session context.

DO $$
DECLARE
    tbl TEXT;
    target_tables TEXT[] := ARRAY[
        'audit_log',
        'contract_chunks',
        'org_credits',
        'credit_ledger',
        'checkpoints',
        'checkpoint_blobs',
        'checkpoint_writes',
        'checkpoint_migrations'
    ];
    has_anon BOOLEAN;
    has_authenticated BOOLEAN;
BEGIN
    SELECT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') INTO has_anon;
    SELECT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') INTO has_authenticated;

    FOREACH tbl IN ARRAY target_tables LOOP
        IF to_regclass(format('public.%I', tbl)) IS NOT NULL THEN
            EXECUTE format('ALTER TABLE public.%I ENABLE ROW LEVEL SECURITY', tbl);
            IF has_anon THEN
                EXECUTE format('REVOKE ALL ON TABLE public.%I FROM anon', tbl);
            END IF;
            IF has_authenticated THEN
                EXECUTE format('REVOKE ALL ON TABLE public.%I FROM authenticated', tbl);
            END IF;
        END IF;
    END LOOP;
END $$;
