"""Per-customer explanation of a churn prediction.

Method (default, works with any model): *baseline substitution*. For each
feature we replace the customer's value with the value of a typical customer
(training median / mode) and measure how much the churn probability moves.
A positive number means "this feature pushes this customer's risk up".

Features that measure the same behaviour (12 viewing metrics, say) are
strongly correlated, and one at a time their individual effects can look
backwards (a model may give "total minutes" a positive weight because "recent
minutes" carries the negative one). Customer-facing explanations therefore use
`explain_groups`, which substitutes a whole behaviour group at once and reports
the group's joint effect.

If `shap` is installed and the chosen model is tree-based, SHAP values are
used for the feature-level view instead (bonus requirement).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.build_features import NUMERIC_FEATURES

LABELS = {
    "age": "Age", "customer_tenure_days": "Tenure (days)", "monthly_price": "Monthly price",
    "auto_renew": "Auto-renew on", "plan_changes": "Plan changes", "total_sessions": "Viewing sessions (12 mo)",
    "total_watch_minutes": "Watch minutes (12 mo)", "avg_watch_time_per_session": "Avg minutes per session",
    "avg_session_minutes": "Avg session length", "avg_completion_pct": "Avg completion %",
    "days_since_last_activity": "Days since last viewing", "login_frequency": "Sessions per active month",
    "active_months": "Months with viewing", "watch_minutes_last_30d": "Watch minutes, last 30 days",
    "watch_minutes_last_90d": "Watch minutes, last 90 days", "monthly_watch_time_trend": "Monthly watch-time trend",
    "recent_vs_prior_ratio": "Last 3 months vs prior 3 months", "consecutive_decline_months": "Consecutive monthly declines",
    "distinct_devices": "Devices used", "mobile_share": "Share of mobile viewing", "distinct_genres": "Genres watched",
    "support_ticket_count": "Support tickets", "open_ticket_count": "Open tickets", "billing_ticket_count": "Billing tickets",
    "avg_customer_satisfaction": "Avg CSAT", "low_csat_tickets": "Tickets rated 1-2", "avg_resolution_hours": "Avg resolution hours",
    "failed_payment_count": "Failed payments", "failed_payment_rate": "Payment failure rate",
    "failed_payments_last_90d": "Failed payments, last 90 days", "feedback_count": "Feedback entries",
    "avg_feedback_rating": "Avg feedback rating", "negative_feedback_count": "Negative feedback entries",
    "engagement_score": "Engagement score", "current_plan": "Plan", "gender": "Gender", "country": "Country",
    "acquisition_channel": "Acquisition channel", "customer_segment": "Customer segment",
    "preferred_language": "Language", "last_payment_method": "Payment method",
}


GROUPS = {
    "Viewing engagement": ["total_sessions", "total_watch_minutes", "avg_watch_time_per_session", "avg_session_minutes",
                           "avg_completion_pct", "days_since_last_activity", "login_frequency", "active_months",
                           "watch_minutes_last_30d", "watch_minutes_last_90d", "monthly_watch_time_trend",
                           "recent_vs_prior_ratio", "consecutive_decline_months", "distinct_devices", "mobile_share",
                           "distinct_genres", "engagement_score"],
    "Billing reliability": ["failed_payment_count", "failed_payment_rate", "failed_payments_last_90d", "last_payment_method"],
    "Support experience": ["support_ticket_count", "open_ticket_count", "billing_ticket_count",
                           "avg_customer_satisfaction", "low_csat_tickets", "avg_resolution_hours"],
    "Feedback": ["feedback_count", "avg_feedback_rating", "negative_feedback_count"],
    "Tenure & plan": ["customer_tenure_days", "monthly_price", "current_plan", "plan_changes", "auto_renew"],
    "Profile & acquisition": ["age", "gender", "country", "acquisition_channel", "customer_segment", "preferred_language"],
}
# what to show the reader for each group
GROUP_EVIDENCE = {
    "Viewing engagement": ["watch_minutes_last_90d", "days_since_last_activity", "recent_vs_prior_ratio"],
    "Billing reliability": ["failed_payment_rate", "failed_payments_last_90d"],
    "Support experience": ["support_ticket_count", "avg_customer_satisfaction", "low_csat_tickets"],
    "Feedback": ["negative_feedback_count", "avg_feedback_rating"],
    "Tenure & plan": ["customer_tenure_days", "current_plan", "auto_renew"],
    "Profile & acquisition": ["customer_segment", "acquisition_channel", "country"],
}


def explain_groups(artifact: dict, row: pd.DataFrame) -> pd.DataFrame:
    """Joint effect of each behaviour group on this customer's churn probability.

    Columns: group, impact (probability points; + raises risk), direction, evidence (readable values).
    """
    from src.models.churn import model_for

    cols = artifact["numeric"] + artifact["categorical"]
    x = row[cols].iloc[[0]].copy()
    cid = row["customer_id"].iloc[0] if "customer_id" in row else None
    model = model_for(artifact, cid)
    ref = artifact["reference_row"]
    p0 = float(model.predict_proba(x)[:, 1][0])
    names = list(GROUPS)
    batch = pd.concat([x] * len(names), ignore_index=True)
    for i, g in enumerate(names):
        for c in GROUPS[g]:
            if c in batch.columns:
                batch.loc[i, c] = ref[c]
    for c in cols:
        if c in NUMERIC_FEATURES:
            batch[c] = pd.to_numeric(batch[c], errors="coerce")
    p = model.predict_proba(batch)[:, 1]
    rows = []
    for i, g in enumerate(names):
        ev = []
        for f in GROUP_EVIDENCE[g]:
            ev.append(f"{LABELS.get(f, f).lower()} {describe_value(f, x.iloc[0][f])} (typical {describe_value(f, ref[f])})")
        rows.append({"group": g, "impact": p0 - float(p[i]), "evidence": "; ".join(ev)})
    out = pd.DataFrame(rows)
    out["direction"] = np.where(out["impact"] > 0.005, "raises risk", np.where(out["impact"] < -0.005, "lowers risk", "neutral"))
    out["impact_pct_points"] = (100 * out["impact"]).round(1)
    return out.reindex(out["impact"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def explain_customer(artifact: dict, row: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """Return the features that move this customer's churn probability most.

    Columns: feature, label, value, typical, impact (probability points), direction.
    """
    from src.models.churn import model_for

    cols = artifact["numeric"] + artifact["categorical"]
    x = row[cols].iloc[[0]].copy()
    cid = row["customer_id"].iloc[0] if "customer_id" in row else None
    model = model_for(artifact, cid)
    contrib = _shap_contributions(artifact, model, x)
    if contrib is None:
        contrib = _substitution_contributions(artifact, model, x)
    ref = artifact["reference_row"]
    out = pd.DataFrame({"feature": list(contrib.keys()), "impact": list(contrib.values())})
    out["label"] = out["feature"].map(LABELS).fillna(out["feature"])
    out["value"] = [x.iloc[0][f] for f in out["feature"]]
    out["typical"] = [ref.get(f) for f in out["feature"]]
    out["direction"] = np.where(out["impact"] > 0, "raises risk", "lowers risk")
    out = out.reindex(out["impact"].abs().sort_values(ascending=False).index)
    return out.head(top_n).reset_index(drop=True)


def _substitution_contributions(artifact: dict, model, x: pd.DataFrame) -> dict[str, float]:
    ref = artifact["reference_row"]
    cols = list(x.columns)
    p0 = float(model.predict_proba(x)[:, 1][0])
    batch = pd.concat([x] * len(cols), ignore_index=True)
    for i, c in enumerate(cols):
        batch.loc[i, c] = ref[c]
    # keep numeric columns numeric after substitution
    for c in cols:
        if c in NUMERIC_FEATURES:
            batch[c] = pd.to_numeric(batch[c], errors="coerce")
    p = model.predict_proba(batch)[:, 1]
    return {c: p0 - float(p[i]) for i, c in enumerate(cols)}


def _shap_contributions(artifact: dict, model, x: pd.DataFrame) -> dict[str, float] | None:  # pragma: no cover
    """SHAP for tree models when the library is installed; otherwise None."""
    try:
        import shap
    except Exception:
        return None
    try:
        cal = model
        pipe = cal.calibrated_classifiers_[0].estimator
        prep, est = pipe.named_steps["prep"], pipe.named_steps["model"]
        if not hasattr(est, "estimators_") and "XGB" not in type(est).__name__ and "Gradient" not in type(est).__name__:
            return None
        Xt = prep.transform(x)
        values = shap.TreeExplainer(est).shap_values(Xt)
        values = values[1] if isinstance(values, list) else values
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[..., 1]
        names = prep.get_feature_names_out()
        out: dict[str, float] = {}
        for name, v in zip(names, values[0]):
            base = next((c for c in artifact["categorical"] if name.startswith(c + "_")), None)
            base = base or name.replace("missingindicator_", "")
            out[base] = out.get(base, 0.0) + float(v)
        # SHAP values are in log-odds; rescale so they sum to the probability gap
        p0 = float(cal.predict_proba(x)[:, 1][0])
        total = sum(out.values()) or 1.0
        gap = p0 - artifact["base_rate"]
        return {k: v / total * gap for k, v in out.items()}
    except Exception:
        return None


def describe_value(feature: str, value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "no data"
    if feature in ("failed_payment_rate", "mobile_share"):
        return f"{float(value):.0%}"
    if feature == "recent_vs_prior_ratio":
        return f"{float(value):.2f}x"
    if feature == "days_since_last_activity":
        return f"{float(value):.0f} days"
    if feature == "customer_tenure_days":
        return f"{float(value) / 365:.1f} years"
    if feature == "auto_renew":
        return "yes" if float(value) >= 0.5 else "no"
    if isinstance(value, (int, float, np.floating, np.integer)):
        v = float(value)
        return f"{v:,.0f}" if abs(v) >= 10 or v == int(v) else f"{v:.2f}"
    return str(value)
