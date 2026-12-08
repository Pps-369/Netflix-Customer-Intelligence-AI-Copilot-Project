"""The schema the copilot is allowed to query, read straight from schema.sql.

Used twice: to describe the database to the LLM, and by the SQL guard to
check every table and column name in generated SQL.
"""
from __future__ import annotations

import re
from functools import lru_cache

from src import config

SCHEMA_FILE = config.DATABASE_DIR / "schema.sql"

TABLE_NOTES = {
    "customers": "one row per customer (hub table). country is canonical (20 names + 'Unknown').",
    "subscription_plans": "plan catalogue: Basic 6.99, Standard 15.49, Premium 22.99 USD/month.",
    "subscriptions": "one row per plan segment; a customer's latest row is their current plan. "
                     "subscription_status: Active / Cancelled / Plan Changed.",
    "content": "catalogue of 500 titles.",
    "viewing_activity": "viewing sessions, 2025-07-01 to 2026-06-30.",
    "payments": "billing transactions (to 2026-05-31). Revenue = SUM(amount) WHERE payment_status = 'Success'.",
    "support_tickets": "support tickets with free-text ticket_description. CSAT is NULL for Pending/Escalated tickets.",
    "customer_feedback": "reviews; use sentiment_validated (rating-based) rather than sentiment_label.",
    "churn_labels": "1 row per customer; churned TRUE/FALSE, churn_date and churn_reason when churned.",
    "customer_scores": "model outputs per customer: churn_probability (0-1), risk_tier High/Medium/Low, "
                       "segment_name, clv_predicted, revenue_at_risk_12m, health_score, recommended_action.",
}

BUSINESS_RULES = [
    "Today is the snapshot date 2026-06-30; never use CURRENT_DATE or NOW().",
    "Active customer = churn_labels.churned = FALSE (equivalently their latest subscription is 'Active').",
    "Churn rate = 100.0 * AVG(CASE WHEN churned THEN 1.0 ELSE 0 END).",
    "Revenue comes from payments with payment_status = 'Success'; MRR = SUM(monthly_price) of subscriptions with subscription_status = 'Active'.",
    "Current plan = plan of the customer's latest subscription row; for active customers use subscriptions WHERE subscription_status = 'Active'.",
    "High-risk customers: customer_scores.risk_tier = 'High' (only meaningful for active customers).",
    "Round displayed decimals with ROUND(CAST(x AS NUMERIC), 2).",
]


@lru_cache(maxsize=1)
def load_schema() -> dict[str, list[tuple[str, str, str]]]:
    """{table: [(column, type, comment), ...]} parsed from schema.sql."""
    text = SCHEMA_FILE.read_text(encoding="utf-8")
    tables: dict[str, list[tuple[str, str, str]]] = {}
    for m in re.finditer(r"CREATE TABLE (\w+) \((.*?)\n\);", text, re.S):
        cols = []
        for line in m.group(2).splitlines():
            line = line.strip()
            if not line or line.startswith("CONSTRAINT") or line.startswith("--"):
                continue
            comment = line.split("--", 1)[1].strip() if "--" in line else ""
            parts = line.split("--")[0].strip().rstrip(",").split()
            if len(parts) >= 2:
                cols.append((parts[0], " ".join(parts[1:]).replace("NOT NULL", "").strip(), comment))
        tables[m.group(1)] = cols
    return tables


def columns_of(table: str) -> set[str]:
    return {c for c, _, _ in load_schema().get(table, [])}


def all_columns() -> set[str]:
    return {c for cols in load_schema().values() for c, _, _ in cols}


def schema_prompt() -> str:
    lines = []
    for t, cols in load_schema().items():
        lines.append(f"TABLE {t} -- {TABLE_NOTES.get(t, '')}")
        for c, typ, comment in cols:
            lines.append(f"  {c} {typ}" + (f"  -- {comment}" if comment else ""))
    lines.append("JOIN KEYS: customer_id links every table to customers; subscriptions.plan_id -> subscription_plans; "
                 "viewing_activity.content_id -> content; payments.subscription_id -> subscriptions.")
    lines.append("RULES:\n- " + "\n- ".join(BUSINESS_RULES))
    return "\n".join(lines)
