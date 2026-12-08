"""Test helper: run SQL on a PostgreSQL server through the `psql` command line.

Used only when SQLAlchemy/psycopg2 are not installed (for example in a bare CI
image that still has a PostgreSQL server). Set PSQL_CMD, e.g.

    PSQL_CMD="psql -h localhost -p 5432 -U postgres -d netflix"
"""
from __future__ import annotations

import io
import os
import shlex
import subprocess

import pandas as pd

from src.database.connection import Database, Dialect


def psql_runner(cmd: str | None = None):
    cmd = cmd or os.environ.get("PSQL_CMD", "")
    if not cmd:
        return None

    def run(sql: str) -> pd.DataFrame:
        proc = subprocess.run(shlex.split(cmd) + ["-X", "-q", "--csv", "-v", "ON_ERROR_STOP=1", "-c", sql],
                              capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or "psql failed")
        out = proc.stdout.strip()
        return pd.read_csv(io.StringIO(out)) if out else pd.DataFrame()

    return run


class PsqlDatabase(Database):
    """Database subclass that reads through psql (read-only use in tests)."""

    def __init__(self, cmd: str):
        self.engine = None
        self.sqlite_path = None
        self.dialect = Dialect("postgresql")
        self._run = psql_runner(cmd)

    def describe(self) -> str:
        return "PostgreSQL (psql test backend)"

    def exists(self) -> bool:
        return True

    def table_names(self) -> list[str]:
        return self._run("SELECT table_name FROM information_schema.tables WHERE table_schema='public'")["table_name"].tolist()

    def query(self, sql, params=None, timeout_s=None):
        if params:
            for k, v in params.items():
                lit = "NULL" if v is None else (str(v) if isinstance(v, (int, float)) else "'" + str(v).replace("'", "''") + "'")
                sql = sql.replace(f":{k}", lit)
        if timeout_s:
            sql = f"SET statement_timeout = {int(timeout_s * 1000)}; {sql}"
        return self._run(sql)
