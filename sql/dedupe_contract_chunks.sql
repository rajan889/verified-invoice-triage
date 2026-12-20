-- Non-destructive, idempotent deduplication and unique-index migration
-- for public.contract_chunks in Supabase PostgreSQL.
--
-- Notes:
--   * Zero DROP TABLE statements; Supabase RLS and anon/authenticated revokes stay intact.
--   * Run Step A first to preview any duplicate (org_id, contract_id, clause_id) groups.
--   * If any legacy rows differ only by whitespace or letter casing, inspect/normalize them
--     before running Step B.

-- ============================================================================
-- Step A (Preview only): inspect duplicate (org_id, contract_id, clause_id)
-- ============================================================================
SELECT
    org_id,
    contract_id,
    clause_id,
    COUNT(*) AS duplicate_count,
    ARRAY_AGG(id ORDER BY created_at DESC, id DESC) AS row_ids
FROM public.contract_chunks
GROUP BY org_id, contract_id, clause_id
HAVING COUNT(*) > 1
ORDER BY org_id, contract_id, clause_id;

-- ============================================================================
-- Step B (Dedupe + Unique Index): keep newest row per group, then add index
-- ============================================================================
DELETE FROM public.contract_chunks
WHERE id IN (
    SELECT id
    FROM (
        SELECT
            id,
            ROW_NUMBER() OVER (
                PARTITION BY org_id, contract_id, clause_id
                ORDER BY created_at DESC, id DESC
            ) AS rn
        FROM public.contract_chunks
    ) ranked
    WHERE rn > 1
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_contract_chunks_org_contract_clause
ON public.contract_chunks (org_id, contract_id, clause_id);
