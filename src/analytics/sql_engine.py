"""SQLite analytical database builder and SQL query execution engine."""

from __future__ import annotations

import contextlib
import logging
import sqlite3
from pathlib import Path
from typing import Dict

import pandas as pd

from src.config import SQL_DIR, SQLITE_DB_PATH

logger = logging.getLogger(__name__)


def build_sqlite_database(
    cleaned_tables: Dict[str, pd.DataFrame],
    orders_master: pd.DataFrame,
    order_items_enriched: pd.DataFrame,
    customers_rfm: pd.DataFrame,
    db_path: Path = SQLITE_DB_PATH,
) -> Path:
    """Create/refresh the SQLite database with normalized and analytical tables."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        with conn:
            # Store normalized raw-cleaned tables
            for name, df in cleaned_tables.items():
                if df is None or df.empty:
                    continue
                df_to_write = df.copy()
                for col in df_to_write.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns:
                    df_to_write[col] = df_to_write[col].dt.strftime("%Y-%m-%d %H:%M:%S")
                df_to_write.to_sql(name, conn, if_exists="replace", index=False)

            # Store analytical fact/mart tables for fast SQL querying
            for name, df in (
                ("orders_master", orders_master),
                ("order_items_enriched", order_items_enriched),
                ("customers_rfm", customers_rfm),
            ):
                df_w = df.copy()
                for col in df_w.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns:
                    df_w[col] = df_w[col].dt.strftime("%Y-%m-%d %H:%M:%S")
                for col in df_w.select_dtypes(include=["bool"]).columns:
                    df_w[col] = df_w[col].astype(int)
                df_w.to_sql(name, conn, if_exists="replace", index=False)

            # Add analytical indexes
            index_stmts = [
                "CREATE INDEX IF NOT EXISTS idx_orders_id ON orders(order_id);",
                "CREATE INDEX IF NOT EXISTS idx_orders_cust ON orders(customer_id);",
                "CREATE INDEX IF NOT EXISTS idx_items_order ON order_items(order_id);",
                "CREATE INDEX IF NOT EXISTS idx_items_prod ON order_items(product_id);",
                "CREATE INDEX IF NOT EXISTS idx_pay_order ON payments(order_id);",
                "CREATE INDEX IF NOT EXISTS idx_master_month ON orders_master(purchase_month);",
                "CREATE INDEX IF NOT EXISTS idx_master_state ON orders_master(customer_state);",
                "CREATE INDEX IF NOT EXISTS idx_master_cust ON orders_master(customer_unique_id);",
            ]
            for stmt in index_stmts:
                conn.execute(stmt)

    logger.info("SQLite database built at %s", db_path)
    return db_path


def run_sql_query(query: str, db_path: Path = SQLITE_DB_PATH) -> pd.DataFrame:
    """Execute a read-only SQL query against the SQLite database and return a DataFrame."""
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found at {db_path}. Run the data pipeline first.")
    with contextlib.closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
        return pd.read_sql_query(query, conn)


def parse_named_sql_queries(sql_file: Path = SQL_DIR / "analytics_queries.sql") -> Dict[str, str]:
    """Parse named SQL queries separated by `-- @name: <key>` markers."""
    if not sql_file.exists():
        raise FileNotFoundError(f"SQL query file not found: {sql_file}")

    queries: Dict[str, str] = {}
    current_name: str | None = None
    buffer: list[str] = []

    for line in sql_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("-- @name:"):
            if current_name and buffer:
                queries[current_name] = "\n".join(buffer).strip()
            current_name = stripped.split(":", 1)[1].strip()
            buffer = []
        elif current_name is not None:
            buffer.append(line)

    if current_name and buffer:
        queries[current_name] = "\n".join(buffer).strip()

    return queries


def execute_all_analytics_queries(
    db_path: Path = SQLITE_DB_PATH,
    sql_file: Path = SQL_DIR / "analytics_queries.sql",
) -> Dict[str, pd.DataFrame]:
    """Execute every named query in `analytics_queries.sql` and return results dict."""
    queries = parse_named_sql_queries(sql_file)
    results: Dict[str, pd.DataFrame] = {}
    for name, sql in queries.items():
        results[name] = run_sql_query(sql, db_path=db_path)
    return results
