"""Capability 3 — ML prediction explainer.

customer_id -> churn probability + the features that move it (from the same
fold model that scored the customer) + concrete facts pulled from the database
(viewing trend, failed payments, last support contact) -> a business-language
explanation. The LLM may only use numbers from the facts; otherwise a template
is used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd

from src import config
from src.database.connection import Database, get_db, to_bool
from src.features.build_features import load_features
from src.llm.audit import log_event
from src.llm.client import get_llm
from src.llm.grounding import ungrounded_numbers
from src.models.common import load_artifact
from src.models.explain import describe_value, explain_customer, explain_groups


@dataclass
class Explanation:
    customer_id: str
    found: bool = True
    probability: float = 0.0
    risk_tier: str = ""
    facts: dict = field(default_factory=dict)
    drivers: pd.DataFrame | None = None          # behaviour groups (customer-facing)
    feature_drivers: pd.DataFrame | None = None  # individual features (analyst detail)
    monthly_minutes: pd.DataFrame | None = None
    text: str = ""
    mode: str = "offline"


@lru_cache(maxsize=1)
def _features() -> pd.DataFrame:
    return load_features().set_index("customer_id", drop=False)


@lru_cache(maxsize=1)
def _churn_artifact() -> dict:
    return load_artifact("churn_model")


def clear_cache() -> None:
    _features.cache_clear()
    _churn_artifact.cache_clear()


def gather_facts(customer_id: str, db: Database | None = None) -> dict | None:
    db = db or get_db()
    d = db.dialect
    prof = db.query(
        "SELECT c.customer_id, c.first_name, c.last_name, c.country, c.customer_segment, c.registration_date, "
        "cl.churned, cs.churn_probability, cs.risk_tier, cs.segment_name, cs.clv_actual, cs.clv_predicted, "
        "cs.revenue_at_risk_12m, cs.health_score, cs.recommended_action "
        "FROM customers c JOIN churn_labels cl ON cl.customer_id = c.customer_id "
        "LEFT JOIN customer_scores cs ON cs.customer_id = c.customer_id WHERE c.customer_id = :cid",
        {"cid": customer_id})
    if prof.empty:
        return None
    p = prof.iloc[0].to_dict()
    sub = db.query(
        "SELECT sp.plan_name, s.monthly_price, s.auto_renew, s.subscription_start_date FROM subscriptions s "
        "JOIN subscription_plans sp ON sp.plan_id = s.plan_id WHERE s.customer_id = :cid "
        "ORDER BY s.subscription_start_date DESC", {"cid": customer_id})
    monthly = db.query(
        f"SELECT {d.year_month('viewing_date')} AS month, SUM(watch_duration_minutes) AS minutes, COUNT(*) AS sessions "
        f"FROM viewing_activity WHERE customer_id = :cid GROUP BY {d.year_month('viewing_date')} ORDER BY month",
        {"cid": customer_id})
    pays = db.query(
        "SELECT payment_date, payment_status, failed_payment_reason, amount FROM payments WHERE customer_id = :cid "
        "ORDER BY payment_date DESC", {"cid": customer_id})
    tix = db.query(
        "SELECT ticket_date, issue_category, issue_subcategory, ticket_status, customer_satisfaction_score "
        "FROM support_tickets WHERE customer_id = :cid ORDER BY ticket_date DESC", {"cid": customer_id})

    # viewing trend: last 2 calendar months vs the 2 before (empty months count as 0)
    months = pd.period_range(end=pd.Period(config.AS_OF_DATE, "M"), periods=12, freq="M").astype(str)
    mm = monthly.set_index("month")["minutes"].reindex(months, fill_value=0) if len(monthly) else pd.Series(0, index=months)
    recent, prior = float(mm.iloc[-2:].sum()), float(mm.iloc[-4:-2].sum())
    change = None if prior == 0 else round(100 * (recent - prior) / prior)
    failed = pays[pays["payment_status"] == "Failed"]
    last_ticket = tix.iloc[0].to_dict() if len(tix) else None

    facts = {
        "customer_id": customer_id,
        "name": f"{p['first_name']} {p['last_name']}",
        "country": p["country"],
        "account_type": p["customer_segment"],
        "status": "Churned" if to_bool(p["churned"]) else "Active",
        "plan": sub.iloc[0]["plan_name"] if len(sub) else None,
        "monthly_price": float(sub.iloc[0]["monthly_price"]) if len(sub) else None,
        "auto_renew": to_bool(sub.iloc[0]["auto_renew"]) if len(sub) else None,
        "plan_changes": max(len(sub) - 1, 0),
        "tenure_days": int((pd.Timestamp(config.AS_OF_DATE) - pd.Timestamp(p["registration_date"])).days),
        "churn_probability_pct": None if pd.isna(p["churn_probability"]) else round(100 * float(p["churn_probability"]), 1),
        "risk_tier": p["risk_tier"],
        "segment": p["segment_name"],
        "lifetime_value": None if pd.isna(p["clv_actual"]) else round(float(p["clv_actual"]), 2),
        "revenue_at_risk_12m": None if pd.isna(p["revenue_at_risk_12m"]) else round(float(p["revenue_at_risk_12m"]), 2),
        "health_score": None if pd.isna(p["health_score"]) else float(p["health_score"]),
        "recommended_action": p["recommended_action"],
        "watch_minutes_last_2_months": int(recent),
        "watch_minutes_prior_2_months": int(prior),
        "watch_change_pct": change,
        "last_viewing_month": monthly["month"].iloc[-1] if len(monthly) else None,
        "payments_total": int(len(pays)),
        "failed_payments_total": int(len(failed)),
        "last_failed_payment": None if failed.empty else f"{str(failed.iloc[0]['payment_date'])[:10]} ({failed.iloc[0]['failed_payment_reason']})",
        "support_tickets": int(len(tix)),
        "last_ticket": None if last_ticket is None else (
            f"{str(last_ticket['ticket_date'])[:10]}: {last_ticket['issue_subcategory']} ({last_ticket['ticket_status']}"
            + ("" if pd.isna(last_ticket['customer_satisfaction_score']) else f", CSAT {int(last_ticket['customer_satisfaction_score'])}/5")
            + ")"),
    }
    return {"facts": facts, "monthly": mm.rename("minutes").reset_index().rename(columns={"index": "month"})}


def _template(facts: dict, groups: pd.DataFrame) -> str:
    f = facts
    lead = (f"{f['name']} ({f['customer_id']}, {f['plan']} plan, {f['country']}) has a churn probability of "
            f"{f['churn_probability_pct']}%, which puts them in the **{f['risk_tier']}** risk tier.")
    ups = groups[groups["direction"] == "raises risk"].head(3)
    downs = groups[groups["direction"] == "lowers risk"].head(2)
    if len(ups):
        body = " What pushes the risk up: " + "; ".join(
            f"**{r.group.lower()}** (+{r.impact_pct_points:.1f} pts: {r.evidence})" for r in ups.itertuples()) + "."
    else:
        body = " None of the behaviour groups raises the risk above a typical customer's."
    if len(downs):
        body += " Working in their favour: " + "; ".join(
            f"{r.group.lower()} ({r.impact_pct_points:.1f} pts)" for r in downs.itertuples()) + "."
    detail = []
    if f["watch_change_pct"] is not None:
        direction = "dropped" if f["watch_change_pct"] < 0 else "rose"
        detail.append(f"viewing {direction} {abs(f['watch_change_pct'])}% over the last two months "
                      f"({f['watch_minutes_prior_2_months']} -> {f['watch_minutes_last_2_months']} minutes)")
    elif f["watch_minutes_last_2_months"] == 0:
        detail.append("no viewing at all in the last four months")
    if f["failed_payments_total"]:
        detail.append(f"{f['failed_payments_total']} failed payment(s), most recently {f['last_failed_payment']}")
    if f["last_ticket"]:
        detail.append(f"last support contact {f['last_ticket']}")
    tail = (" In the records: " + "; ".join(detail) + ".") if detail else ""
    action = f" Recommended next step: **{f['recommended_action']}**." if f.get("recommended_action") else ""
    return f"{lead}{body}{tail}{action}"


SYSTEM = """You explain churn-model predictions to retention managers.
Write 3-5 sentences in plain business English: the risk level, the 2-3 main reasons (use the drivers and facts),
and what that means for the business. Use ONLY numbers that appear in the facts or drivers. No bullet points,
no technical jargon such as 'feature' or 'coefficient'."""


def explain(customer_id: str, db: Database | None = None) -> Explanation:
    customer_id = customer_id.strip().upper()
    out = Explanation(customer_id=customer_id)
    gathered = gather_facts(customer_id, db)
    feats = _features()
    if gathered is None or customer_id not in feats.index:
        out.found = False
        out.text = f"No customer with id {customer_id}."
        return out
    facts = gathered["facts"]
    art = _churn_artifact()
    groups = explain_groups(art, feats.loc[[customer_id]])
    drivers = explain_customer(art, feats.loc[[customer_id]])
    out.facts, out.drivers, out.feature_drivers, out.monthly_minutes = facts, groups, drivers, gathered["monthly"]
    out.probability = (facts["churn_probability_pct"] or 0) / 100
    out.risk_tier = facts["risk_tier"]
    template = _template(facts, groups)
    out.text, out.mode = template, "offline"
    llm = get_llm()
    if llm.available:
        drv = groups[["group", "impact_pct_points", "direction", "evidence"]]
        resp = llm.complete(SYSTEM, f"Facts:\n{facts}\n\nDrivers (joint effect of each behaviour group, in percentage "
                                    f"points of churn probability; evidence shows the customer's values vs a typical "
                                    f"customer):\n{drv.to_string(index=False)}", max_tokens=400)
        if resp:
            bad = ungrounded_numbers(resp.text, [facts, drv, drivers])
            if not bad:
                out.text, out.mode = resp.text, f"llm:{resp.provider}"
            else:
                out.mode = "offline (LLM text contained unverified numbers)"
    log_event("explainer", customer_id=customer_id, probability=out.probability, mode=out.mode)
    return out
