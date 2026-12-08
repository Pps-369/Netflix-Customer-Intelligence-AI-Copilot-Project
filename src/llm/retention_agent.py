"""Capability 6 — retention strategy recommendation (rules + LLM).

The rules in src/models/retention.py decide *what* to do (risk x value matrix
plus signal-based tactics), so decisions are consistent and auditable. The LLM
only writes it up: a short rationale and a ready-to-send outreach message.
Offline, both come from templates.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.database.connection import Database, get_db, to_bool
from src.llm.audit import log_event
from src.llm.client import get_llm
from src.llm.explainer import _features
from src.models.retention import ACTION_DETAIL, MATRIX, recommend, value_tiers


@dataclass
class RetentionPlan:
    customer_id: str
    found: bool = True
    decision: dict = field(default_factory=dict)
    profile: dict = field(default_factory=dict)
    rationale: str = ""
    message: str = ""
    mode: str = "offline"


def _profile(customer_id: str, db: Database) -> dict | None:
    df = db.query(
        "SELECT c.customer_id, c.first_name, c.country, cl.churned, cs.churn_probability, cs.risk_tier, "
        "cs.segment_name, cs.clv_predicted, cs.revenue_at_risk_12m, cs.recommended_action "
        "FROM customers c JOIN churn_labels cl ON cl.customer_id = c.customer_id "
        "JOIN customer_scores cs ON cs.customer_id = c.customer_id WHERE c.customer_id = :cid", {"cid": customer_id})
    return None if df.empty else df.iloc[0].to_dict()


def plan_for_customer(customer_id: str, db: Database | None = None) -> RetentionPlan:
    db = db or get_db()
    cid = customer_id.strip().upper()
    out = RetentionPlan(cid)
    prof = _profile(cid, db)
    feats = _features()
    if prof is None or cid not in feats.index:
        out.found = False
        out.rationale = f"No scored customer with id {cid}."
        return out
    f = feats.loc[cid].to_dict()
    scores = db.query("SELECT cs.customer_id, cs.clv_predicted, s.monthly_price FROM customer_scores cs "
                      "JOIN subscriptions s ON s.customer_id = cs.customer_id AND s.subscription_status = 'Active'")
    tiers = value_tiers(scores["clv_predicted"].astype(float), scores["monthly_price"].astype(float))
    tiers.index = scores["customer_id"]
    value = tiers.get(cid, "Medium")
    row = {**f, **prof, "value_tier": value, "churn_probability": float(prof["churn_probability"])}
    decision = recommend(row)
    if to_bool(prof["churned"]):
        decision = {"action": "Win-back (already churned)", "priority": 6,
                    "detail": "Customer has already cancelled; include in win-back campaigns rather than retention.",
                    "tactics": [], "reasons": ["customer has churned"]}
    out.decision, out.profile = decision, {**prof, "value_tier": value, "current_plan": f.get("current_plan")}

    first = prof["first_name"]
    out.rationale = (f"**{decision['action']}** (priority {decision['priority']} of 6). Why: "
                     + "; ".join(decision["reasons"]) + ". " + decision["detail"])
    perk = {"Immediate personal outreach": "a free month on us", "Targeted retention offer": "30% off your next two months",
            "Automated promo campaign": "a discounted month", "Proactive check-in": "a few picks we think you'll love",
            "Engagement nudge": "new picks based on what you watch", "Reward & upsell": "a thank-you upgrade trial"}
    out.message = (f"Hi {first}, thanks for being with us. We'd love to keep making your evenings better — here's "
                   f"{perk.get(decision['action'], 'something special')} as a thank you. Reply to this message if "
                   f"anything about your account isn't working the way it should.")
    llm = get_llm()
    if llm.available and decision["action"] not in ("No action needed", "Win-back (already churned)"):
        system = ("You are a retention marketer. Given a decision already made by business rules, write (1) a 2-sentence "
                  "internal rationale for the retention team and (2) a warm, short outreach message (max 70 words) to the "
                  "customer. Do not change the action or invent discounts beyond the tactics listed. "
                  "Return JSON with keys rationale and message.")
        resp = llm.complete_json(system, f"Customer: {out.profile}\nDecision: {decision}")
        if resp and resp.get("message"):
            out.rationale = f"**{decision['action']}** (priority {decision['priority']} of 6). " + str(resp.get("rationale", ""))
            out.message = str(resp["message"])
            out.mode = f"llm:{llm.provider}"
    log_event("retention", customer_id=cid, action=decision["action"], mode=out.mode)
    return out


def portfolio(db: Database | None = None) -> pd.DataFrame:
    """Active customers grouped by recommended action, with revenue at risk."""
    db = db or get_db()
    df = db.query("""
        SELECT cs.recommended_action, cs.risk_tier, COUNT(*) AS customers,
               ROUND(CAST(SUM(cs.revenue_at_risk_12m) AS NUMERIC), 2) AS revenue_at_risk_12m,
               ROUND(CAST(AVG(cs.churn_probability) * 100 AS NUMERIC), 1) AS avg_churn_probability_pct
        FROM customer_scores cs JOIN churn_labels cl ON cl.customer_id = cs.customer_id
        WHERE NOT cl.churned
        GROUP BY cs.recommended_action, cs.risk_tier""")
    order = {a: p for (_, _), (a, p) in MATRIX.items()}
    df["priority"] = df["recommended_action"].map(order)
    df["what_to_do"] = df["recommended_action"].map(ACTION_DETAIL)
    return df.sort_values(["priority", "revenue_at_risk_12m"], ascending=[True, False]).reset_index(drop=True)
