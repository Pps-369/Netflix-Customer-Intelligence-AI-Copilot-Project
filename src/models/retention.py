"""Retention strategy rules (copilot capability 6, rules half).

A transparent risk x value matrix picks the main action; customer-specific
signals add tactics. The LLM later turns this into a written plan, but the
decision itself is rule-based so it is auditable and consistent.

                  | Low value               | Medium value            | High value
    High risk     | Automated promo campaign| Targeted retention offer| Immediate personal outreach
    Medium risk   | Engagement nudge        | Engagement nudge        | Proactive check-in
    Low risk      | No action needed        | No action needed        | Reward & upsell
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MATRIX = {
    ("High", "High"): ("Immediate personal outreach", 1),
    ("High", "Medium"): ("Targeted retention offer", 2),
    ("High", "Low"): ("Automated promo campaign", 3),
    ("Medium", "High"): ("Proactive check-in", 3),
    ("Medium", "Medium"): ("Engagement nudge", 4),
    ("Medium", "Low"): ("Engagement nudge", 4),
    ("Low", "High"): ("Reward & upsell", 5),
    ("Low", "Medium"): ("No action needed", 6),
    ("Low", "Low"): ("No action needed", 6),
}

ACTION_DETAIL = {
    "Immediate personal outreach": "Call or personal email from the retention team within 48 hours, with a tailored loyalty offer (e.g. one month free or a plan discount).",
    "Targeted retention offer": "Send a time-limited discount or free upgrade matched to their plan and viewing habits.",
    "Automated promo campaign": "Add to the automated win-back email/push campaign; low-cost incentive only.",
    "Proactive check-in": "Friendly check-in message plus personalised recommendations; no discount yet.",
    "Engagement nudge": "Personalised 'new for you' recommendations and reminders of unfinished titles.",
    "Reward & upsell": "Thank-you perk and an offer to try a higher tier or add a profile.",
    "No action needed": "Keep in regular lifecycle communications.",
}


def value_tiers(clv_predicted: pd.Series, monthly_price: pd.Series) -> pd.Series:
    """High / Medium / Low value from predicted CLV and current price (equal weight percentiles)."""
    score = 0.5 * clv_predicted.rank(pct=True) + 0.5 * monthly_price.rank(pct=True)
    return pd.Series(np.where(score >= 0.70, "High", np.where(score >= 0.30, "Medium", "Low")), index=clv_predicted.index)


def recommend(row: dict | pd.Series) -> dict:
    """Return the action, priority (1 = most urgent), tactics and the reasons behind them."""
    r = dict(row)
    risk, value = r.get("risk_tier", "Low"), r.get("value_tier", "Medium")
    action, priority = MATRIX.get((risk, value), ("No action needed", 6))
    reasons = [f"{risk} churn risk ({r.get('churn_probability', 0):.0%}) and {value.lower()} customer value"]
    tactics = []

    def num(key, default=0.0):
        v = r.get(key, default)
        try:
            return default if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
        except (TypeError, ValueError):
            return default

    if risk != "Low":
        if num("failed_payments_last_90d") >= 1 or num("failed_payment_rate") >= 0.15:
            tactics.append("Fix billing first: send a card-update reminder and retry the failed payment.")
            reasons.append(f"payment failure rate {num('failed_payment_rate'):.0%}")
        if num("low_csat_tickets") >= 1 or num("open_ticket_count") >= 1:
            tactics.append("Service recovery: a support lead follows up on the open or poorly rated ticket.")
            reasons.append("unresolved or low-rated support contact")
        if num("days_since_last_activity") > 45:
            tactics.append("Re-engage: personalised picks based on their favourite genres.")
            reasons.append(f"no viewing for {num('days_since_last_activity'):.0f} days")
        elif num("recent_vs_prior_ratio", 1) < 0.7:
            tactics.append("Re-engage: personalised picks based on their favourite genres.")
            reasons.append("viewing in the last 3 months is well below the 3 months before")
        if num("auto_renew", 1) < 0.5:
            tactics.append("Encourage switching auto-renew back on (small bonus for doing so).")
            reasons.append("auto-renew is off")
        if r.get("current_plan") == "Basic" and risk == "High":
            tactics.append("Price-sensitive: offer a discounted Standard trial rather than a cash discount.")
    return {"action": action, "priority": priority, "detail": ACTION_DETAIL[action],
            "tactics": tactics, "reasons": reasons}


def recommend_all(df: pd.DataFrame) -> pd.DataFrame:
    recs = [recommend(r) for r in df.to_dict(orient="records")]
    return pd.DataFrame({"customer_id": df["customer_id"].values,
                         "recommended_action": [x["action"] for x in recs],
                         "action_priority": [x["priority"] for x in recs]})
