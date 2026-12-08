"""Database access for the whole project.

Two back ends share one interface:

* PostgreSQL  - used when DATABASE_URL is set (needs SQLAlchemy + psycopg2).
* SQLite      - zero-setup fallback at data/netflix.db (Python standard library).

All analytics SQL in the app is written in the common subset of both
dialects; the few functions that differ (month truncation, day differences)
come from `Dialect` below.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src import config

TABLE_ORDER = [
    "customers", "subscription_plans", "subscriptions", "content", "viewing_activity",
    "payments", "support_tickets", "customer_feedback", "churn_labels", "customer_scores",
]


@dataclass(frozen=True)
class Dialect:
    """SQL snippets that differ between PostgreSQL and SQLite."""
    name: str

    def month_start(self, col: str) -> str:
        if self.name == "postgresql":
            return f"CAST(DATE_TRUNC('month', {col}) AS DATE)"
        return f"DATE({col}, 'start of month')"

    def year_month(self, col: str) -> str:
        if self.name == "postgresql":
            return f"TO_CHAR({col}, 'YYYY-MM')"
        return f"STRFTIME('%Y-%m', {col})"

    def days_between(self, later: str, earlier: str) -> str:
        if self.name == "postgresql":
            return f"(CAST({later} AS DATE) - CAST({earlier} AS DATE))"
        return f"CAST(JULIANDAY({later}) - JULIANDAY({earlier}) AS INTEGER)"

    def date_literal(self, iso: str) -> str:
        return f"DATE '{iso}'" if self.name == "postgresql" else f"'{iso}'"

    def hint(self) -> str:
        """Short guidance given to the LLM when it writes SQL."""
        if self.name == "postgresql":
            return ("PostgreSQL. Use DATE_TRUNC('month', d), TO_CHAR(d,'YYYY-MM'), date arithmetic like "
                    "d - DATE '2026-01-01' (gives days), ROUND(CAST(x AS NUMERIC), 2). Booleans are TRUE/FALSE.")
        return ("SQLite. Dates are 'YYYY-MM-DD' text: use STRFTIME('%Y-%m', d), DATE(d,'start of month'), "
                "JULIANDAY(a)-JULIANDAY(b) for day differences, DATE('2026-06-30','-90 days'). "
                "Booleans are 1/0 (TRUE/FALSE also work). There is no DATE_TRUNC, TO_CHAR or INTERVAL.")


class QueryTimeout(RuntimeError):
    pass


class Database:
    """Thin wrapper with the handful of operations the project needs."""

    def __init__(self, url: str | None = None, sqlite_path: Path | None = None):
        url = (url if url is not None else config.DATABASE_URL).strip()
        self._lock = threading.Lock()
        if url.startswith("postgres"):
            try:
                from sqlalchemy import create_engine
            except ImportError as e:  # pragma: no cover
                raise RuntimeError("PostgreSQL needs `pip install sqlalchemy psycopg2-binary`") from e
            if url.startswith("postgres://"):
                url = "postgresql://" + url[len("postgres://"):]
            self.engine = create_engine(url, pool_pre_ping=True)
            self.dialect = Dialect("postgresql")
            self.sqlite_path = None
        else:
            self.engine = None
            self.dialect = Dialect("sqlite")
            self.sqlite_path = Path(sqlite_path or config.SQLITE_PATH)

    # ------------------------------------------------------------------ info
    @property
    def name(self) -> str:
        return self.dialect.name

    def describe(self) -> str:
        if self.engine is not None:
            return f"PostgreSQL ({self.engine.url.host}/{self.engine.url.database})"
        return f"SQLite ({self.sqlite_path.name})"

    def exists(self) -> bool:
        if self.engine is not None:
            try:
                return "customers" in self.table_names()
            except Exception:
                return False
        return self.sqlite_path.exists() and "customers" in self.table_names()

    def table_names(self) -> list[str]:
        if self.engine is not None:
            df = self.query("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'")
            return df["table_name"].tolist()
        df = self.query("SELECT name AS table_name FROM sqlite_master WHERE type = 'table'")
        return df["table_name"].tolist()

    # ----------------------------------------------------------------- query
    def _sqlite_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.sqlite_path, check_same_thread=False)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def query(self, sql: str, params: dict | None = None, timeout_s: float | None = None) -> pd.DataFrame:
        """Run a read query and return a DataFrame. `timeout_s` aborts slow queries."""
        if self.engine is not None:
            from sqlalchemy import text
            with self.engine.connect() as conn:
                if timeout_s:
                    conn.execute(text(f"SET statement_timeout = {int(timeout_s * 1000)}"))
                try:
                    return pd.read_sql_query(text(sql), conn, params=params or {})
                except Exception as e:
                    if "statement timeout" in str(e).lower() or "canceling statement" in str(e).lower():
                        raise QueryTimeout(f"Query exceeded {timeout_s}s") from e
                    raise
        conn = self._sqlite_conn()
        try:
            if timeout_s:
                deadline = time.monotonic() + timeout_s
                conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
            try:
                return pd.read_sql_query(sql, conn, params=params or {})
            except Exception as e:
                if "interrupted" in str(e).lower():
                    raise QueryTimeout(f"Query exceeded {timeout_s}s") from e
                raise
        finally:
            conn.close()

    def scalar(self, sql: str, params: dict | None = None):
        df = self.query(sql, params)
        return None if df.empty else df.iat[0, 0]

    # ----------------------------------------------------------------- write
    def execute_script(self, sql: str) -> None:
        if self.engine is not None:
            from sqlalchemy import text
            statements = [s.strip() for s in _split_sql(sql) if s.strip()]
            with self.engine.begin() as conn:
                for st in statements:
                    conn.execute(text(st))
            return
        conn = self._sqlite_conn()
        try:
            conn.executescript(sql)
            conn.commit()
        finally:
            conn.close()

    def load_table(self, name: str, df: pd.DataFrame, chunk: int = 5000) -> int:
        """Append a DataFrame into an existing table (columns matched by name)."""
        df = _prepare_for_db(df, sqlite=self.engine is None)
        if self.engine is not None:
            # 1,000 rows x <=12 columns keeps each INSERT well under PostgreSQL's 65,535-parameter limit
            df.to_sql(name, self.engine, if_exists="append", index=False, method="multi", chunksize=min(chunk, 1000))
            return len(df)
        conn = self._sqlite_conn()
        try:
            cols = ", ".join(df.columns)
            marks = ", ".join("?" for _ in df.columns)
            rows = df.astype(object).where(df.notna(), None).itertuples(index=False, name=None)
            conn.executemany(f"INSERT INTO {name} ({cols}) VALUES ({marks})", list(rows))
            conn.commit()
            return len(df)
        finally:
            conn.close()

    def replace_rows(self, name: str, df: pd.DataFrame) -> int:
        """Delete everything in `name` then insert df (used for model scores)."""
        with self._lock:
            self.execute_script(f"DELETE FROM {name};")
            return self.load_table(name, df)


def _split_sql(sql: str) -> list[str]:
    """Split a script on semicolons, ignoring `--` comments."""
    lines = [ln.split("--", 1)[0] for ln in sql.splitlines()]
    return " \n".join(lines).split(";")


def _prepare_for_db(df: pd.DataFrame, sqlite: bool = True) -> pd.DataFrame:
    """Plain Python values the drivers understand: ISO date strings, None for missing,
    and booleans as 1/0 for SQLite but real True/False for PostgreSQL BOOLEAN columns."""
    out = df.copy()
    for c in out.columns:
        col = out[c]
        if pd.api.types.is_datetime64_any_dtype(col):
            out[c] = col.dt.strftime("%Y-%m-%d").astype(object).where(col.notna(), None)
        elif pd.api.types.is_bool_dtype(col):
            out[c] = col.astype(int) if sqlite else col.astype(object)
        elif pd.api.types.is_float_dtype(col) or pd.api.types.is_integer_dtype(col) and str(col.dtype) != "Int64":
            continue                                   # pandas converts NaN -> NULL itself
        else:                                          # Int64, strings, objects: pd.NA / NaN -> None
            out[c] = col.astype(object).where(col.notna(), None)
    return out


def to_bool(v) -> bool:
    """Booleans arrive as True/False (psycopg2), 1/0 (SQLite) or 't'/'f' text (CSV exports)."""
    if isinstance(v, str):
        return v.strip().lower() in ("t", "true", "1", "yes", "y")
    try:
        return bool(v) and not (isinstance(v, float) and v != v)
    except Exception:
        return False


_DB: Database | None = None


def get_db() -> Database:
    """Process-wide Database instance."""
    global _DB
    if _DB is None:
        _DB = Database()
    return _DB


def set_db(db: Database) -> None:
    """Swap the global database (used by tests)."""
    global _DB
    _DB = db
