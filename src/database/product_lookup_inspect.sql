-- product_lookup_inspect.sql
-- Run against: data/processed/product_lookup.sqlite
-- Usage: sqlite3 data/processed/product_lookup.sqlite < src/database/product_lookup_inspect.sql

-- ── Summary ───────────────────────────────────────────────────────────────────
SELECT '=== SUMMARY ===' AS '';
SELECT
    COUNT(*)                                         AS total_products,
    COUNT(DISTINCT brand_name)                       AS unique_brands,
    COUNT(DISTINCT class_type)                       AS unique_types,
    SUM(CASE WHEN source = 'LLM_SEARCH_CACHE' THEN 1 ELSE 0 END) AS gemini_identified,
    SUM(CASE WHEN source = 'TTB_COLA'         THEN 1 ELSE 0 END) AS ttb_cola_imported
FROM master_products;

-- ── All products ──────────────────────────────────────────────────────────────
SELECT '' AS '';
SELECT '=== ALL PRODUCTS ===' AS '';
SELECT
    id,
    brand_name,
    item_description  AS product_name,
    class_type        AS type,
    origin,
    source,
    fanciful_name
FROM master_products
ORDER BY id;

-- ── By type ───────────────────────────────────────────────────────────────────
SELECT '' AS '';
SELECT '=== BY TYPE ===' AS '';
SELECT
    COALESCE(NULLIF(class_type, ''), '(unclassified)') AS type,
    COUNT(*)                                            AS count
FROM master_products
GROUP BY class_type
ORDER BY count DESC;

-- ── By source ─────────────────────────────────────────────────────────────────
SELECT '' AS '';
SELECT '=== BY SOURCE ===' AS '';
SELECT
    source,
    COUNT(*) AS count
FROM master_products
GROUP BY source
ORDER BY count DESC;

-- ── Recently added (last 10) ──────────────────────────────────────────────────
SELECT '' AS '';
SELECT '=== RECENTLY ADDED (last 10) ===' AS '';
SELECT
    id,
    brand_name,
    item_description AS product_name,
    class_type       AS type,
    source
FROM master_products
ORDER BY id DESC
LIMIT 10;
