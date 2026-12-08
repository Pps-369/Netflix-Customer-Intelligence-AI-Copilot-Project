"""Business metrics for a date range, computed in SQL that runs on PostgreSQL and SQLite.

Shared by the executive dashboard, the report generator and the root-cause
agent, so a number means the same thing everywhere.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src import config
from src.database.connection import Database, get_db

DATA_COVERAGE = {
    "registrations": ("2019-01-01", "2026-05-31"),
    "payments": ("2019-01-01", "2026-05-31"),
    "viewing": ("2025-07-01", "2026-06-30"),
    "churn_events": ("2025-10-01", "2026-06-30"),
}


@dataclass(frozen=True)
class Period:
    start: str
    end: str
    label: str

    def previous(self, kind: str) -> "Period":
        s, e = pd.Timestamp(self.start), pd.Timestamp(self.end)
        if kind == "weekly":
            ps, pe = s - pd.Timedelta(days=7), e - pd.Timedelta(days=7)
        elif kind == "monthly":
            pe = s - pd.Timedelta(days=1)
            ps = pe.replace(day=1)
        else:  # quarterly
            pe = s - pd.Timedelta(days=1)
            ps = pd.Timestamp(pe.year, 3 * ((pe.month - 1) // 3) + 1, 1)
        return make_period(kind, pe.strftime("%Y-%m-%d"), ps.strftime("%Y-%m-%d"))


def make_period(kind: str, end: str | None = None, start: str | None = None) -> Period:
    e = pd.Timestamp(end or config.AS_OF_DATE)
    if kind == "weekly":
        s = pd.Timestamp(start) if start else e - pd.Timedelta(days=6)
        label = f"Week {s:%d %b} – {e:%d %b %Y}"
    elif kind == "monthly":
        s = pd.Timestamp(start) if start else e.replace(day=1)
        e = (s + pd.offsets.MonthEnd(0))
        label = f"{s:%B %Y}"
    elif kind == "quarterly":
        s = pd.Timestamp(start) if start else pd.Timestamp(e.year, 3 * ((e.month - 1) // 3) + 1, 1)
        e = s + pd.offsets.QuarterEnd(0)
        label = f"Q{(s.month - 1) // 3 + 1} {s.year}"
    else:
        raise ValueError(kind)
    return Period(s.strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d"), label)


def _one(db: Database, sql: str, params: dict) -> dict:
    df = db.query(sql, params)
    return {} if df.empty else {k: (None if pd.isna(v) else v) for k, v in df.iloc[0].to_dict().items()}


def period_metrics(p: Period, country: str | None = None, db: Database | None = None) -> dict:
    """Headline numbers for one period (optionally one country)."""
    db = db or get_db()
    prm = {"s": p.start, "e": p.end}
    cf = ""
    if country:
        prm["country"] = country
        cf = " AND c.country = :country"
    cust = _one(db, f"""
        SELECT
          SUM(CASE WHEN c.registration_date >= :s AND c.registration_date <= :e THEN 1 ELSE 0 END) AS new_customers,
          SUM(CASE WHEN c.registration_date < :s AND (NOT cl.churned OR cl.churn_date >= :s) THEN 1 ELSE 0 END) AS active_at_start,
          SUM(CASE WHEN cl.churned AND cl.churn_date >= :s AND cl.churn_date <= :e THEN 1 ELSE 0 END) AS churned,
          SUM(CASE WHEN c.registration_date <= :e AND (NOT cl.churned OR cl.churn_date > :e) THEN 1 ELSE 0 END) AS active_at_end
        FROM customers c JOIN churn_labels cl ON cl.customer_id = c.customer_id WHERE 1 = 1{cf}""", prm)
    mrr = _one(db, f"""
        SELECT ROUND(CAST(SUM(s.monthly_price) AS NUMERIC), 2) AS mrr_at_end
        FROM customers c JOIN churn_labels cl ON cl.customer_id = c.customer_id
        JOIN subscriptions s ON s.customer_id = c.customer_id
         AND s.subscription_start_date = (SELECT MAX(s2.subscription_start_date) FROM subscriptions s2
                                          WHERE s2.customer_id = c.customer_id AND s2.subscription_start_date <= :e)
        WHERE c.registration_date <= :e AND (NOT cl.churned OR cl.churn_date > :e){cf}""", prm)
    pay = _one(db, f"""
        SELECT ROUND(CAST(SUM(CASE WHEN p.payment_status = 'Success' THEN p.amount ELSE 0 END) AS NUMERIC), 2) AS billed_revenue,
               COUNT(*) AS payments,
               SUM(CASE WHEN p.payment_status = 'Failed' THEN 1 ELSE 0 END) AS failed_payments
        FROM payments p JOIN customers c ON c.customer_id = p.customer_id
        WHERE p.payment_date >= :s AND p.payment_date <= :e{cf}""", prm)
    view = _one(db, f"""
        SELECT COUNT(DISTINCT v.customer_id) AS active_viewers, COUNT(*) AS sessions,
               SUM(v.watch_duration_minutes) AS watch_minutes
        FROM viewing_activity v JOIN customers c ON c.customer_id = v.customer_id
        WHERE v.viewing_date >= :s AND v.viewing_date <= :e{cf}""", prm)
    tix = _one(db, f"""
        SELECT COUNT(*) AS tickets,
               ROUND(CAST(AVG(t.customer_satisfaction_score) AS NUMERIC), 2) AS avg_csat,
               ROUND(CAST(AVG(t.resolution_time_hours) AS NUMERIC), 1) AS avg_resolution_hours,
               SUM(CASE WHEN t.issue_category = 'Billing & Payments' THEN 1 ELSE 0 END) AS billing_tickets
        FROM support_tickets t JOIN customers c ON c.customer_id = t.customer_id
        WHERE t.ticket_date >= :s AND t.ticket_date <= :e{cf}""", prm)
    fb = _one(db, f"""
        SELECT COUNT(*) AS feedback_entries, ROUND(CAST(AVG(f.rating) AS NUMERIC), 2) AS avg_rating,
               SUM(CASE WHEN f.sentiment_validated = 'Negative' THEN 1 ELSE 0 END) AS negative_feedback
        FROM customer_feedback f JOIN customers c ON c.customer_id = f.customer_id
        WHERE f.feedback_date >= :s AND f.feedback_date <= :e{cf}""", prm)
    m = {**cust, **mrr, **pay, **view, **tix, **fb}
    m = {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in m.items()}
    act = m.get("active_at_start") or 0
    m["churn_rate_pct"] = round(100 * (m.get("churned") or 0) / act, 2) if act else None
    m["payment_failure_rate_pct"] = round(100 * m["failed_payments"] / m["payments"], 2) if m.get("payments") else None
    m["minutes_per_viewer"] = round(m["watch_minutes"] / m["active_viewers"], 1) if m.get("active_viewers") else None
    m["negative_feedback_pct"] = round(100 * m["negative_feedback"] / m["feedback_entries"], 1) if m.get("feedback_entries") else None
    return m


def top_breakdowns(p: Period, country: str | None = None, db: Database | None = None, n: int = 5) -> dict[str, pd.DataFrame]:
    db = db or get_db()
    prm = {"s": p.start, "e": p.end}
    cf = ""
    if country:
        prm["country"] = country
        cf = " AND c.country = :country"
    out = {}
    out["top_complaints"] = db.query(f"""
        SELECT t.issue_subcategory, t.issue_category, COUNT(*) AS tickets,
               ROUND(CAST(AVG(t.customer_satisfaction_score) AS NUMERIC), 2) AS avg_csat
        FROM support_tickets t JOIN customers c ON c.customer_id = t.customer_id
        WHERE t.ticket_date >= :s AND t.ticket_date <= :e{cf}
        GROUP BY t.issue_subcategory, t.issue_category ORDER BY tickets DESC, t.issue_subcategory LIMIT {n}""", prm)
    out["churn_reasons"] = db.query(f"""
        SELECT cl.churn_reason, COUNT(*) AS churned_customers
        FROM churn_labels cl JOIN customers c ON c.customer_id = cl.customer_id
        WHERE cl.churned AND cl.churn_date >= :s AND cl.churn_date <= :e{cf}
        GROUP BY cl.churn_reason ORDER BY churned_customers DESC, cl.churn_reason LIMIT {n}""", prm)
    out["churn_by_plan"] = db.query(f"""
        SELECT sp.plan_name,
               SUM(CASE WHEN c.registration_date < :s AND (NOT cl.churned OR cl.churn_date >= :s) THEN 1 ELSE 0 END) AS active_at_start,
               SUM(CASE WHEN cl.churned AND cl.churn_date >= :s AND cl.churn_date <= :e THEN 1 ELSE 0 END) AS churned
        FROM customers c JOIN churn_labels cl ON cl.customer_id = c.customer_id
        JOIN subscriptions s ON s.customer_id = c.customer_id
         AND s.subscription_start_date = (SELECT MAX(s2.subscription_start_date) FROM subscriptions s2 WHERE s2.customer_id = c.customer_id)
        JOIN subscription_plans sp ON sp.plan_id = s.plan_id
        WHERE 1 = 1{cf}
        GROUP BY sp.plan_name ORDER BY sp.plan_name""", prm)
    cbp = out["churn_by_plan"]
    if len(cbp):
        cbp["churn_rate_pct"] = (100 * cbp["churned"] / cbp["active_at_start"].where(cbp["active_at_start"] > 0)).round(2)
    return out


def risk_snapshot(db: Database | None = None, country: str | None = None) -> dict:
    db = db or get_db()
    prm, cf = {}, ""
    if country:
        prm["country"] = country
        cf = " AND c.country = :country"
    return _one(db, f"""
        SELECT SUM(CASE WHEN cs.risk_tier = 'High' THEN 1 ELSE 0 END) AS high_risk_customers,
               SUM(CASE WHEN cs.risk_tier = 'Medium' THEN 1 ELSE 0 END) AS medium_risk_customers,
               ROUND(CAST(SUM(cs.revenue_at_risk_12m) AS NUMERIC), 2) AS revenue_at_risk_12m,
               ROUND(CAST(AVG(cs.churn_probability) * 100 AS NUMERIC), 2) AS avg_churn_probability_pct
        FROM customer_scores cs JOIN churn_labels cl ON cl.customer_id = cs.customer_id
        JOIN customers c ON c.customer_id = cs.customer_id
        WHERE NOT cl.churned{cf}""", prm)


METRIC_SOURCE = {"new_customers": "registrations", "billed_revenue": "payments", "payments": "payments",
                 "failed_payments": "payments", "payment_failure_rate_pct": "payments", "active_viewers": "viewing",
                 "sessions": "viewing", "watch_minutes": "viewing", "minutes_per_viewer": "viewing",
                 "churned": "churn_events", "churn_rate_pct": "churn_events"}


def covered(metric: str, p: Period) -> bool:
    """True when the metric's source data fully covers the period."""
    src = METRIC_SOURCE.get(metric)
    if src is None:
        return True
    a, b = (pd.Timestamp(x) for x in DATA_COVERAGE[src])
    return pd.Timestamp(p.start) >= a and pd.Timestamp(p.end) <= b


def coverage_notes(p: Period) -> list[str]:
    notes = []
    s, e = pd.Timestamp(p.start), pd.Timestamp(p.end)
    for name, (a, b) in DATA_COVERAGE.items():
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        if e < a or s > b:
            notes.append(f"No {name.replace('_', ' ')} data in this period (available {a:%Y-%m-%d} to {b:%Y-%m-%d}).")
        elif s < a or e > b:
            notes.append(f"{name.replace('_', ' ').capitalize()} data only partly covers this period "
                         f"(available {a:%Y-%m-%d} to {b:%Y-%m-%d}).")
    return notes
