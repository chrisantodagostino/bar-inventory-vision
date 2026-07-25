"""Database manager for the local TTB COLA product registry.

This module provides:
1) SQLite schema initialization with FTS5 search support.
2) Streaming CSV ingestion from a local file or remote URL.
3) A self-learning insert path for LLM-discovered products.
"""

from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SOURCE_CSV_PATH = Path(
    os.getenv("TTB_COLA_SOURCE_CSV_PATH", str(RAW_DIR / "ttb_cola_registry.csv"))
)
SOURCE_URL = os.getenv(
    "TTB_COLA_SOURCE_URL",
    "https://colacloud.us/open-data/",
)
SQLITE_PATH = Path(
    os.getenv("PRODUCT_LOOKUP_SQLITE_PATH", str(PROCESSED_DIR / "product_lookup.sqlite"))
)

CHUNK_SIZE = 25_000


def ensure_directories() -> None:
    """Ensure expected data directories exist."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Create a SQLite connection with sensible defaults."""
    target = db_path or SQLITE_PATH
    ensure_directories()
    conn = sqlite3.connect(target)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    return conn


def init_db(db_path: Path | None = None) -> None:
    """Initialize SQLite tables for TTB COLA products and FTS lookups."""
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS master_products (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ttb_id TEXT UNIQUE,
                brand_name TEXT,
                fanciful_name TEXT,
                item_description TEXT UNIQUE,
                class_type TEXT,
                origin TEXT,
                source TEXT DEFAULT 'TTB_COLA'
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS master_products_fts
            USING fts5(
                item_description,
                brand_name,
                fanciful_name,
                content='master_products',
                content_rowid='id'
            );
            """
        )
        conn.commit()
    finally:
        conn.close()


def _clean_text(value: Any) -> str:
    """Normalize scalar values to a compact, searchable string."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return ""
    return " ".join(text.split())


def _normalize_columns(chunk: pd.DataFrame) -> pd.DataFrame:
    """Normalize CSV headers for stable alias matching."""
    chunk.columns = [
        re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")
        for col in chunk.columns
    ]
    return chunk


def _get_first_present_value(row: pd.Series, aliases: list[str]) -> str:
    """Return first non-empty value found among column aliases."""
    for alias in aliases:
        if alias in row.index:
            value = _clean_text(row[alias])
            if value:
                return value
    return ""


COLUMN_ALIASES: dict[str, list[str]] = {
    "ttb_id": [
        "ttb_id",
        "ttbid",
        "ttbidnumber",
        "federal_registry_id",
        "federal_registry_no",
        "registry_id",
        "serial_number",
        "permit_number",
        "cola_id",
        "cola_number",
    ],
    "brand_name": ["brand_name", "brand", "brand_label", "producer_name"],
    "fanciful_name": [
        "fanciful_name",
        "product_name",
        "fanciful",
        "label_name",
        "item_name",
        "trade_name",
    ],
    "class_type": [
        "class_type",
        "class_type_desc",
        "class_type_description",
        "class",
        "type",
        "product_class",
        "class_name",
        "product_type",
        "permittee_type",
    ],
    "origin": [
        "origin",
        "origin_code",
        "country",
        "country_of_origin",
        "origin_name",
        "origin_id",
        "state",
        "company_state",
        "appellation",
    ],
}

# Allow ingestion from COLA Cloud permittees CSV where company_name can serve as brand.
COLUMN_ALIASES["brand_name"].append("company_name")


def _row_to_record(row: pd.Series) -> tuple[str | None, str, str, str, str, str]:
    """Convert a raw CSV row into normalized master_products fields."""
    ttb_raw = _get_first_present_value(row, COLUMN_ALIASES["ttb_id"])[:64]
    ttb_id = ttb_raw or None
    brand_name = _get_first_present_value(row, COLUMN_ALIASES["brand_name"])
    fanciful_name = _get_first_present_value(row, COLUMN_ALIASES["fanciful_name"])
    class_type = _get_first_present_value(row, COLUMN_ALIASES["class_type"])
    origin = _get_first_present_value(row, COLUMN_ALIASES["origin"])

    item_parts = [part for part in [brand_name, fanciful_name, class_type] if part]
    item_description = " ".join(item_parts)
    item_description = _clean_text(item_description)

    return ttb_id, brand_name, fanciful_name, item_description, class_type, origin


def download_source_csv(source_url: str | None = None, target_path: Path | None = None) -> Path:
    """Download source CSV using streaming requests.

    Raises:
        RuntimeError: If the download fails or returns a non-CSV response.
    """
    url = source_url or SOURCE_URL
    destination = target_path or SOURCE_CSV_PATH
    ensure_directories()

    try:
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            content_type = (response.headers.get("content-type") or "").lower()
            if "html" in content_type and not str(url).lower().endswith(".csv"):
                raise RuntimeError(
                    "Source URL appears to be a web page, not a CSV file. "
                    "Set TTB_COLA_SOURCE_URL to a direct CSV export URL."
                )

            with destination.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
    except requests.RequestException as exc:
        raise RuntimeError(f"Failed to download source CSV from {url}: {exc}") from exc

    if destination.stat().st_size == 0:
        raise RuntimeError(f"Downloaded file is empty: {destination}")

    return destination


def _insert_rows(
    conn: sqlite3.Connection,
    rows: list[tuple[str | None, str, str, str, str, str]],
) -> int:
    """Insert records with INSERT OR IGNORE and return inserted row count."""
    if not rows:
        return 0

    before = conn.total_changes
    conn.executemany(
        """
        INSERT OR IGNORE INTO master_products (
            ttb_id,
            brand_name,
            fanciful_name,
            item_description,
            class_type,
            origin,
            source
        ) VALUES (?, ?, ?, ?, ?, ?, 'TTB_COLA')
        """,
        rows,
    )
    return conn.total_changes - before


def rebuild_fts(conn: sqlite3.Connection) -> None:
    """Rebuild FTS index from the content table for consistency."""
    conn.execute("INSERT INTO master_products_fts(master_products_fts) VALUES('rebuild')")


def _build_fts_query(query_text: str, max_terms: int = 12) -> str:
    """Build a safe FTS5 OR query from free-form text."""
    cleaned = _clean_text(query_text).lower()
    if not cleaned:
        return ""

    terms: list[str] = []
    for part in cleaned.split():
        token = re.sub(r"[^a-z0-9]+", "", part)
        if not token or len(token) < 2:
            continue
        terms.append(token)

    deduped = list(dict.fromkeys(terms))[:max_terms]
    if not deduped:
        return ""
    return " OR ".join(deduped)


def search_master_products(
    query_text: str,
    limit: int = 10,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Thin FTS search API for direct OCR token-to-product lookups."""
    if limit <= 0:
        return []

    init_db(db_path)
    conn = get_connection(db_path)
    conn.row_factory = sqlite3.Row

    try:
        fts_query = _build_fts_query(query_text)
        if not fts_query:
            return []

        rows = conn.execute(
            """
            SELECT
                mp.id,
                mp.ttb_id,
                mp.brand_name,
                mp.fanciful_name,
                mp.item_description,
                mp.class_type,
                mp.origin,
                mp.source,
                bm25(master_products_fts) AS rank
            FROM master_products_fts
            JOIN master_products mp ON mp.id = master_products_fts.rowid
            WHERE master_products_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (fts_query, int(limit)),
        ).fetchall()

        if rows:
            return [dict(row) for row in rows]

        fallback_like = f"%{_clean_text(query_text)}%"
        rows = conn.execute(
            """
            SELECT
                id,
                ttb_id,
                brand_name,
                fanciful_name,
                item_description,
                class_type,
                origin,
                source,
                NULL AS rank
            FROM master_products
            WHERE item_description LIKE ? OR brand_name LIKE ? OR fanciful_name LIKE ?
            LIMIT ?
            """,
            (fallback_like, fallback_like, fallback_like, int(limit)),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def populate_database(
    source_csv_path: Path | None = None,
    source_url: str | None = None,
    sqlite_path: Path | None = None,
) -> dict[str, int]:
    """Populate master_products from TTB COLA CSV using chunked ingestion."""
    csv_path = source_csv_path or SOURCE_CSV_PATH
    db_path = sqlite_path or SQLITE_PATH

    ensure_directories()
    init_db(db_path)

    if not csv_path.exists():
        download_source_csv(source_url=source_url, target_path=csv_path)

    conn = get_connection(db_path)
    total_seen = 0
    total_inserted = 0

    try:
        for chunk in pd.read_csv(
            csv_path,
            chunksize=CHUNK_SIZE,
            dtype=str,
            encoding="utf-8",
            on_bad_lines="skip",
        ):
            chunk = _normalize_columns(chunk)

            batch: list[tuple[str | None, str, str, str, str, str]] = []
            for _, row in chunk.iterrows():
                total_seen += 1
                ttb_id, brand_name, fanciful_name, item_description, class_type, origin = _row_to_record(row)

                if not item_description:
                    continue

                batch.append(
                    (
                        ttb_id,
                        brand_name,
                        fanciful_name,
                        item_description,
                        class_type,
                        origin,
                    )
                )

            if batch:
                total_inserted += _insert_rows(conn, batch)
                conn.commit()

        rebuild_fts(conn)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    return {
        "rows_seen": total_seen,
        "rows_inserted": total_inserted,
    }


def save_llm_discovered_product(
    canonical_name: str,
    brand_name: str,
    class_type: str = "",
    db_path: Path | None = None,
) -> bool:
    """Persist an LLM-discovered product and sync it into FTS immediately."""
    item_description = _clean_text(canonical_name)
    if not item_description:
        return False

    normalized_brand = _clean_text(brand_name)
    normalized_class = _clean_text(class_type)

    init_db(db_path)
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO master_products (
                ttb_id,
                brand_name,
                fanciful_name,
                item_description,
                class_type,
                origin,
                source
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                None,
                normalized_brand,
                "",
                item_description,
                normalized_class,
                "",
                "LLM_SEARCH_CACHE",
            ),
        )

        row = conn.execute(
            """
            SELECT id, item_description, brand_name, fanciful_name
            FROM master_products
            WHERE item_description = ?
            LIMIT 1
            """,
            (item_description,),
        ).fetchone()
        if row:
            conn.execute(
                """
                INSERT OR REPLACE INTO master_products_fts(
                    rowid,
                    item_description,
                    brand_name,
                    fanciful_name
                ) VALUES (?, ?, ?, ?)
                """,
                (row[0], row[1] or "", row[2] or "", row[3] or ""),
            )

        conn.commit()
        return cur.rowcount > 0
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def run_pipeline() -> None:
    """Run schema initialization and source ingestion from configured defaults."""
    init_db()
    stats = populate_database()
    print(
        "TTB COLA registry sync complete:",
        {
            "source_csv": str(SOURCE_CSV_PATH),
            "sqlite_path": str(SQLITE_PATH),
            **stats,
        },
    )


if __name__ == "__main__":
    try:
        run_pipeline()
    except Exception as exc:
        print(f"TTB COLA sync failed: {exc}")
        raise