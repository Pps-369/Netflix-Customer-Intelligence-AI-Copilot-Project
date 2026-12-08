"""Validation layer for generated SQL (PRD 12, capability 1 — non-negotiable rules).

1. Exactly one statement, and it must be a SELECT (a WITH ... SELECT is allowed).
2. INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE (and other write/admin
   keywords) are rejected before anything reaches the database.
3. Every table and column name is checked against schema.sql.
4. A row cap is applied by wrapping the query; the timeout is enforced by the
   database layer (statement_timeout on PostgreSQL, a progress handler on SQLite).

The checker is a tokenizer, not a full SQL parser: it is deliberately strict.
Anything it cannot place (an unknown identifier) is rejected, and the error
is fed back to the LLM for one self-correction attempt.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.llm.schema_catalog import all_columns, columns_of, load_schema

BLOCKED = {
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE", "CREATE", "GRANT", "REVOKE",
    "MERGE", "UPSERT", "COPY", "CALL", "EXEC", "EXECUTE", "DO", "ATTACH", "DETACH", "PRAGMA", "VACUUM",
    "REINDEX", "ANALYZE", "COMMENT", "SECURITY", "LOCK", "SET", "RESET", "LISTEN", "NOTIFY", "LOAD",
    "IMPORT", "INTO",
}
BLOCKED_FUNCTIONS = {
    "pg_sleep", "pg_read_file", "pg_read_binary_file", "pg_ls_dir", "lo_import", "lo_export", "dblink",
    "pg_terminate_backend", "pg_cancel_backend", "load_extension", "readfile", "writefile", "set_config",
    "current_setting", "pg_stat_file", "query_to_xml",
}

SQL_KEYWORDS = {
    "SELECT", "FROM", "WHERE", "GROUP", "BY", "ORDER", "HAVING", "LIMIT", "OFFSET", "AS", "ON", "JOIN", "INNER",
    "LEFT", "RIGHT", "FULL", "OUTER", "CROSS", "NATURAL", "USING", "AND", "OR", "NOT", "IN", "IS", "NULL", "LIKE",
    "ILIKE", "BETWEEN", "CASE", "WHEN", "THEN", "ELSE", "END", "DISTINCT", "ALL", "ANY", "SOME", "EXISTS", "UNION",
    "INTERSECT", "EXCEPT", "WITH", "RECURSIVE", "ASC", "DESC", "NULLS", "FIRST", "LAST", "OVER", "PARTITION",
    "ROWS", "RANGE", "PRECEDING", "FOLLOWING", "UNBOUNDED", "CURRENT", "ROW", "WINDOW", "FILTER", "WITHIN",
    "TRUE", "FALSE", "INTERVAL", "DATE", "TIMESTAMP", "TIME", "ZONE", "AT", "CAST", "NUMERIC", "DECIMAL", "INTEGER",
    "INT", "BIGINT", "SMALLINT", "REAL", "FLOAT", "DOUBLE", "PRECISION", "TEXT", "VARCHAR", "CHAR", "BOOLEAN",
    "YEAR", "MONTH", "DAY", "WEEK", "QUARTER", "HOUR", "MINUTE", "SECOND", "DOW", "ISODOW", "EPOCH", "VALUES",
    "LATERAL", "ESCAPE", "SIMILAR", "TO", "FETCH", "NEXT", "ONLY", "TIES", "COLLATE", "GROUPS", "EXCLUDE",
    "OTHERS", "NO", "ACTION", "LEADING", "TRAILING", "BOTH", "FOR",
}
FUNCTIONS = {
    "COUNT", "SUM", "AVG", "MIN", "MAX", "ROUND", "COALESCE", "NULLIF", "ABS", "CEIL", "CEILING", "FLOOR", "POWER",
    "SQRT", "LN", "LOG", "EXP", "MOD", "GREATEST", "LEAST", "UPPER", "LOWER", "LENGTH", "TRIM", "LTRIM", "RTRIM",
    "SUBSTR", "SUBSTRING", "REPLACE", "CONCAT", "POSITION", "STRPOS", "SPLIT_PART", "LEFT", "RIGHT", "INITCAP",
    "DATE_TRUNC", "DATE_PART", "EXTRACT", "TO_CHAR", "TO_DATE", "AGE", "NOW", "MAKE_DATE", "STRFTIME", "JULIANDAY",
    "DATE", "DATETIME", "ROW_NUMBER", "RANK", "DENSE_RANK", "NTILE", "LAG", "LEAD", "FIRST_VALUE", "LAST_VALUE",
    "NTH_VALUE", "PERCENT_RANK", "CUME_DIST", "PERCENTILE_CONT", "PERCENTILE_DISC", "MODE", "STDDEV", "STDDEV_POP",
    "STDDEV_SAMP", "VARIANCE", "VAR_POP", "VAR_SAMP", "CORR", "STRING_AGG", "GROUP_CONCAT", "ARRAY_AGG", "BOOL_AND",
    "BOOL_OR", "IIF", "IFNULL", "TYPEOF", "GENERATE_SERIES", "INSTR", "PRINTF", "FORMAT", "RANDOM", "SIGN",
    "WIDTH_BUCKET", "TOTAL", "UNNEST",
}
_ALLOWED_WORDS = SQL_KEYWORDS | FUNCTIONS


@dataclass
class GuardResult:
    ok: bool
    sql: str
    errors: list[str] = field(default_factory=list)
    tables: set[str] = field(default_factory=set)

    @property
    def message(self) -> str:
        return "; ".join(self.errors)


_TOKEN = re.compile(
    r"""(?P<str>'(?:[^']|'')*')|(?P<qid>"(?:[^"]|"")*")|(?P<num>\d+(?:\.\d+)?)|"""
    r"""(?P<id>[A-Za-z_][A-Za-z0-9_]*)|(?P<op>::|<=|>=|<>|!=|\|\||[(),.;*=<>+\-/%])|(?P<ws>\s+)|(?P<other>.)""",
    re.S)


def strip_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    return re.sub(r"--[^\n]*", " ", sql)


def _tokens(sql: str) -> list[tuple[str, str]]:
    out = []
    for m in _TOKEN.finditer(sql):
        kind = m.lastgroup
        if kind != "ws":
            out.append((kind, m.group()))
    return out


def clean_sql(sql: str) -> str:
    """Remove markdown fences, comments and a trailing semicolon."""
    sql = re.sub(r"^```(?:sql)?|```$", "", sql.strip(), flags=re.I | re.M).strip()
    return strip_comments(sql).strip().rstrip(";").strip()


def validate_sql(sql: str) -> GuardResult:
    sql = clean_sql(sql)
    errors: list[str] = []
    if not sql:
        return GuardResult(False, sql, ["Empty query."])
    toks = _tokens(sql)

    # 1) single SELECT statement
    if any(k == "op" and v == ";" for k, v in toks):
        errors.append("Only one statement is allowed.")
    first = next((v.upper() for k, v in toks if k == "id"), "")
    if first not in ("SELECT", "WITH"):
        errors.append("Only SELECT queries are allowed.")
    if any(k == "other" for k, _ in toks):
        bad = "".join(v for k, v in toks if k == "other")
        errors.append(f"Unexpected characters: {bad[:20]!r}.")

    # 2) blocked keywords / functions (string literals were tokenised separately, so text inside quotes is fine)
    words = [(i, v) for i, (k, v) in enumerate(toks) if k == "id"]
    for i, w in words:
        if w.upper() in BLOCKED:
            errors.append(f"Blocked keyword: {w.upper()}.")
        if w.lower() in BLOCKED_FUNCTIONS:
            errors.append(f"Blocked function: {w}.")
    if errors:
        return GuardResult(False, sql, sorted(set(errors), key=errors.index))

    # 3) identifiers against the schema
    schema = load_schema()
    known_tables = set(schema)
    cte_names, aliases, output_aliases = set(), {}, set()
    referenced_tables: set[str] = set()

    up = [(k, v, v.upper() if k == "id" else v) for k, v in toks]
    for i, (k, v, u) in enumerate(up):
        if k != "id":
            continue
        nxt = up[i + 1] if i + 1 < len(up) else ("", "", "")
        prev = up[i - 1] if i > 0 else ("", "", "")
        # CTE:  WITH name AS (  /  , name AS (   (the name may itself be a keyword, e.g. "quarter")
        if nxt[2] == "AS" and i + 2 < len(up) and up[i + 2][1] == "(" and prev[2] in ("WITH", ",", "RECURSIVE"):
            cte_names.add(v.lower())
        # output alias:  ... AS alias
        if prev[2] == "AS" and nxt[1] != "(":
            output_aliases.add(v.lower())
        # WINDOW w AS (...)
        if prev[2] == "WINDOW":
            output_aliases.add(v.lower())

    for i, (k, v, u) in enumerate(up):
        if k != "id" or u not in ("FROM", "JOIN"):
            continue
        j = i + 1
        while j < len(up):
            k2, v2, u2 = up[j]
            if v2 == "(":
                break  # subquery
            if k2 == "id" and (u2 not in SQL_KEYWORDS or v2.lower() in cte_names or v2.lower() in known_tables):
                name = v2.lower()
                if name in known_tables:
                    referenced_tables.add(name)
                elif (name not in cte_names and name not in all_columns() and up[j - 1][1] != "."
                      and not (j + 1 < len(up) and up[j + 1][1] == "(")):
                    errors.append(f"Unknown table: {v2}.")   # (a known column here = EXTRACT(x FROM col))
                # alias after table:  table alias | table AS alias
                a = j + 1
                if a < len(up) and up[a][2] == "AS":
                    a += 1
                if a < len(up) and up[a][0] == "id" and up[a][2] not in SQL_KEYWORDS:
                    aliases[up[a][1].lower()] = name
                    j = a
                # comma-separated FROM list
                if j + 1 < len(up) and up[j + 1][1] == ",":
                    j += 2
                    continue
            break

    known_cols = all_columns()
    for i, (k, v, u) in enumerate(up):
        if k != "id":
            continue
        nxt = up[i + 1] if i + 1 < len(up) else ("", "", "")
        prev = up[i - 1] if i > 0 else ("", "", "")
        low = v.lower()
        if nxt[1] == ".":                                   # qualifier: table or alias
            if low not in known_tables and low not in aliases and low not in cte_names:
                errors.append(f"Unknown table or alias: {v}.")
            continue
        if prev[1] == ".":                                  # qualified column
            q = up[i - 2][1].lower() if i >= 2 else ""
            table = aliases.get(q, q)
            if table in known_tables and low not in columns_of(table):
                errors.append(f"Unknown column: {table}.{v}.")
            elif table not in known_tables and table not in cte_names and low not in known_cols:
                errors.append(f"Unknown column: {v}.")
            continue
        if u in _ALLOWED_WORDS or nxt[1] == "(" and u in FUNCTIONS:
            continue
        if low in known_tables or low in cte_names or low in aliases or low in output_aliases or low in known_cols:
            continue
        if prev[2] in ("AS",):
            continue
        errors.append(f"Unknown identifier: {v}.")

    errors = sorted(set(errors), key=errors.index)
    return GuardResult(not errors, sql, errors, referenced_tables)


def apply_row_limit(sql: str, limit: int) -> str:
    """Cap the result size without changing the query's meaning."""
    return f"SELECT * FROM (\n{clean_sql(sql)}\n) AS capped_result LIMIT {int(limit)}"
