"""Capability 1 — Text-to-SQL.

question -> SQL (LLM, or the semantic layer offline) -> validation -> execution
(row cap + timeout) -> plain-language answer -> audit log.

With an LLM, a validation or execution error is fed back once so the model
can correct its own query. Earlier turns are passed in for follow-ups such as
"now split that by plan" (conversation memory).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import pandas as pd

from src import config
from src.database.connection import Database, QueryTimeout, get_db
from src.llm.audit import log_event
from src.llm.client import get_llm
from src.llm.grounding import ungrounded_numbers
from src.llm.schema_catalog import schema_prompt
from src.llm.semantic import few_shot_examples, question_to_sql
from src.llm.sql_guard import apply_row_limit, validate_sql


@dataclass
class SQLAnswer:
    question: str
    sql: str | None = None
    data: pd.DataFrame | None = None
    answer: str = ""
    status: str = "error"            # ok | blocked | error | no_match
    error: str | None = None
    mode: str = "offline"
    chart: dict = field(default_factory=dict)
    attempts: int = 0
    seconds: float = 0.0
    truncated: bool = False
    notes: list[str] = field(default_factory=list)


SYSTEM = """You translate business questions into ONE read-only SQL query for a streaming-subscription database.
Database dialect: {dialect}

{schema}

Rules:
- Output a single SELECT (WITH ... SELECT allowed). Never modify data.
- Use only the tables and columns listed above.
- Prefer aggregated answers; for lists add ORDER BY and LIMIT 50 or less.
- Give every computed column a clear snake_case alias.
- If the question cannot be answered from this data, return sql = null and explain why in "assumptions".

Examples:
{examples}

Return JSON: {{"sql": "...", "chart": {{"type": "bar|line|none", "x": "<column>", "y": "<column>"}}, "assumptions": "<one sentence>"}}"""

ANSWER_SYSTEM = """You are a data analyst. Answer the user's question in 2-4 sentences using ONLY the query result shown.
Quote numbers exactly as they appear in the result (you may round). Do not speculate about causes.
If the result is empty, say so plainly."""


def _history_messages(history: list[dict] | None) -> list[dict]:
    msgs = []
    for turn in (history or [])[-3:]:
        if turn.get("sql"):
            msgs.append({"role": "user", "content": turn["question"]})
            msgs.append({"role": "assistant", "content": f'{{"sql": "{turn["sql"]}"}}'})
    return msgs


def _default_chart(df: pd.DataFrame) -> dict:
    if df is None or df.empty or len(df.columns) < 2 or len(df) < 2:
        return {"type": "none"}
    x = df.columns[0]
    nums = [c for c in df.columns[1:] if pd.api.types.is_numeric_dtype(df[c])]
    if not nums:
        return {"type": "none"}
    if x in ("month", "year", "week", "date"):
        return {"type": "line" if len(df) <= 500 else "none", "x": x, "y": nums[0]}
    return {"type": "bar" if len(df) <= 60 else "none", "x": x, "y": nums[0]}


def run_sql(db: Database, sql: str) -> tuple[pd.DataFrame, bool]:
    capped = apply_row_limit(sql, config.SQL_ROW_LIMIT + 1)
    df = db.query(capped, timeout_s=config.SQL_TIMEOUT_SECONDS)
    truncated = len(df) > config.SQL_ROW_LIMIT
    return df.head(config.SQL_ROW_LIMIT), truncated


def offline_answer(question: str, df: pd.DataFrame, description: str) -> str:
    if df is None or df.empty:
        return "The query returned no rows."
    lead = "Result" if description.strip() == question.strip() else description[:1].upper() + description[1:]
    if len(df) == 1 and len(df.columns) == 1:
        return f"{lead}: **{_fmt(df.iat[0, 0])}**."
    if len(df) == 1 and len(df.columns) == 2 and df.columns[1] in ("customers", "records"):
        return f"{lead}: **{_fmt(df.iat[0, 0])}** (based on {_fmt(df.iat[0, 1])} {df.columns[1]})."
    if len(df) == 1 and len(df.columns) <= 4:
        parts = [f"{c.replace('_', ' ')}: **{_fmt(df.iloc[0][c])}**" for c in df.columns]
        return f"{lead} — " + ", ".join(parts) + "."
    first, nums = df.columns[0], [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if nums and first not in nums:
        m = nums[0]
        top = df.iloc[0]
        if first in ("month", "year"):
            last = df.iloc[-1]
            return (f"{lead}: {len(df)} periods, from **{_fmt(top[m])}** in {top[first]} "
                    f"to **{_fmt(last[m])}** in {last[first]}.")
        hi = df.loc[df[m].idxmax()]
        lo = df.loc[df[m].idxmin()]
        return (f"{lead}: highest is **{hi[first]}** ({_fmt(hi[m])}), lowest is "
                f"**{lo[first]}** ({_fmt(lo[m])}) across {len(df)} groups.")
    return f"{lead}: {len(df)} rows returned."


def _fmt(v) -> str:
    import numbers
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, numbers.Integral):
        return f"{int(v):,}"
    if isinstance(v, numbers.Real):
        v = float(v)
        if v.is_integer():
            return f"{int(v):,}"
        return f"{v:,.2f}" if abs(v) < 1000 else f"{v:,.0f}"
    return str(v)


def ask(question: str, history: list[dict] | None = None, db: Database | None = None) -> SQLAnswer:
    db = db or get_db()
    llm = get_llm()
    res = SQLAnswer(question=question)
    t0 = time.perf_counter()
    description = question

    if llm.available:
        res.mode = f"llm:{llm.provider}"
        system = SYSTEM.format(dialect=db.dialect.hint(), schema=schema_prompt(),
                               examples=few_shot_examples(db.dialect))
        messages = _history_messages(history) + [{"role": "user", "content": question}]
        for attempt in (1, 2):
            res.attempts = attempt
            out = llm.complete_json(system, messages)
            if out is None:
                res.status, res.error = "error", f"The language model did not return a query ({llm.last_error or 'invalid JSON'})."
                break
            sql = out.get("sql")
            if not sql:
                res.status, res.error = "no_match", out.get("assumptions") or "The question can't be answered from this data."
                break
            res.chart = out.get("chart") or {}
            if out.get("assumptions"):
                res.notes.append(out["assumptions"])
            guard = validate_sql(sql)
            res.sql = guard.sql
            if not guard.ok:
                res.status, res.error = "blocked", guard.message
                feedback = f"The query was rejected by the validator: {guard.message}. Fix it and return JSON again."
            else:
                try:
                    res.data, res.truncated = run_sql(db, guard.sql)
                    res.status, res.error = "ok", None
                    break
                except QueryTimeout:
                    res.status, res.error = "error", f"Query took longer than {config.SQL_TIMEOUT_SECONDS}s and was stopped."
                    feedback = "The query timed out. Write a simpler, more aggregated query."
                except Exception as e:
                    res.status, res.error = "error", str(e).splitlines()[0][:300]
                    feedback = f"The database returned an error: {res.error}. Fix the query and return JSON again."
            messages = messages + [{"role": "assistant", "content": f'{{"sql": "{sql}"}}'},
                                   {"role": "user", "content": feedback}]
    else:
        built = question_to_sql(question, db.dialect)
        res.attempts = 1
        if built is None:
            res.status = "no_match"
            res.error = ("Offline mode can answer questions about churn, revenue, payments, tickets, viewing, feedback "
                         "and risk, broken down by country, plan, channel, month and similar. Add an LLM API key "
                         "for free-form questions.")
        else:
            sql, description, notes = built
            res.notes += notes
            guard = validate_sql(sql)
            res.sql = guard.sql
            if not guard.ok:  # should never happen; the semantic layer only emits safe SQL
                res.status, res.error = "blocked", guard.message
            else:
                try:
                    res.data, res.truncated = run_sql(db, guard.sql)
                    res.status = "ok"
                except Exception as e:
                    res.status, res.error = "error", str(e).splitlines()[0][:300]

    if res.status == "ok":
        if not res.chart or res.chart.get("x") not in (res.data.columns if res.data is not None else []):
            res.chart = _default_chart(res.data)
        res.answer = _answer(question, res, description, llm)
    res.seconds = time.perf_counter() - t0
    log_event("text_to_sql", question=question, sql=res.sql, status=res.status, error=res.error,
              rows=None if res.data is None else len(res.data), mode=res.mode, attempts=res.attempts,
              seconds=round(res.seconds, 2))
    return res


def _answer(question: str, res: SQLAnswer, description: str, llm) -> str:
    fallback = offline_answer(question, res.data, description)
    if not llm.available:
        return fallback
    preview = res.data.head(30).to_markdown(index=False)
    resp = llm.complete(ANSWER_SYSTEM, f"Question: {question}\nRows returned: {len(res.data)}\n\nResult:\n{preview}",
                        max_tokens=300)
    if resp is None:
        return fallback
    if ungrounded_numbers(resp.text, [res.data.head(30)]):
        return fallback + " *(AI wording withheld: it contained numbers not in the result.)*"
    return resp.text
