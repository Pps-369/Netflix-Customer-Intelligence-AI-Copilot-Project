"""Customer-level feature table (one row per customer).

Framing — why a snapshot, and what is excluded
------------------------------------------------
The dataset is a single snapshot taken on 2026-06-30 (config.AS_OF_DATE). The
churn label and the behaviour that drives it (per the dataset dictionary:
plan, engagement trajectory, recent watch minutes, payment failures, ticket
volume, CSAT, tenure, auto-renew) are all defined over the same observation
window, so features are computed over that window as of the snapshot date.

Columns that *encode the outcome itself* are never used as features:
subscription_status, subscription_end_date, cancellation_date,
cancellation_reason, churn_date, churn_reason, and the cleaning flag
payments.after_cancellation (it is derived from cancellation_date).

notebooks/04_churn_prediction.ipynb documents the alternative we tested and
rejected: cutting each churner's history at their churn date inflates ROC-AUC
to ~0.83 purely because active customers' cut-off lands on the May-June 2026
viewing surge. With calendar-matched cut-offs the lift disappears.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

# Columns that would leak the label if used as model inputs
LEAKY_COLUMNS = {
    "subscription_status", "subscription_end_date", "cancellation_date", "cancellation_reason",
    "churn_date", "churn_reason", "after_cancellation", "churned",
}

NUMERIC_FEATURES = [
    "age", "customer_tenure_days", "monthly_price", "auto_renew", "plan_changes",
    "total_sessions", "total_watch_minutes", "avg_watch_time_per_session", "avg_session_minutes",
    "avg_completion_pct", "days_since_last_activity", "login_frequency", "active_months",
    "watch_minutes_last_30d", "watch_minutes_last_90d", "monthly_watch_time_trend",
    "recent_vs_prior_ratio", "consecutive_decline_months", "distinct_devices", "mobile_share",
    "distinct_genres", "support_ticket_count", "open_ticket_count", "billing_ticket_count",
    "avg_customer_satisfaction", "low_csat_tickets", "avg_resolution_hours",
    "failed_payment_count", "failed_payment_rate", "failed_payments_last_90d",
    "feedback_count", "avg_feedback_rating", "negative_feedback_count", "engagement_score",
]
CATEGORICAL_FEATURES = [
    "current_plan", "gender", "country", "acquisition_channel", "customer_segment", "preferred_language",
    "last_payment_method",
]
ID_AND_TARGETS = ["customer_id", "churned", "customer_lifetime_value"]


def _monthly_minutes(viewing: pd.DataFrame, as_of: pd.Timestamp, months: int = 12) -> pd.DataFrame:
    """Customer x month grid of watch minutes (0 where no viewing)."""
    end = as_of.to_period("M")
    periods = pd.period_range(end - (months - 1), end, freq="M")
    v = viewing[viewing["viewing_date"] <= as_of].copy()
    v["period"] = v["viewing_date"].dt.to_period("M")
    grid = v.groupby(["customer_id", "period"])["watch_duration_minutes"].sum().unstack(fill_value=0)
    return grid.reindex(columns=periods, fill_value=0)


def _slope(row: np.ndarray) -> float:
    x = np.arange(len(row), dtype=float)
    if np.allclose(row, row[0]):
        return 0.0
    return float(np.polyfit(x, row, 1)[0])


def _decline_streak(row: np.ndarray) -> int:
    """Number of consecutive month-over-month declines ending in the latest month."""
    streak = 0
    for i in range(len(row) - 1, 0, -1):
        if row[i] < row[i - 1]:
            streak += 1
        else:
            break
    return streak


def build_customer_features(t: dict[str, pd.DataFrame], as_of: str = config.AS_OF_DATE) -> pd.DataFrame:
    """Return one row per customer with features, the churn label and CLV."""
    as_of_ts = pd.Timestamp(as_of)
    cust = t["customers"].set_index("customer_id")
    subs = t["subscriptions"].sort_values(["customer_id", "subscription_start_date"])
    plans = t["subscription_plans"].set_index("plan_id")
    view = t["viewing_activity"]
    pays = t["payments"]
    tix = t["support_tickets"]
    fb = t["customer_feedback"]
    content = t["content"].set_index("content_id")

    f = pd.DataFrame(index=cust.index)
    f.index.name = "customer_id"

    # --- demographics & account
    f["age"] = cust["age"].astype(float)
    for c in ("gender", "country", "acquisition_channel", "customer_segment", "preferred_language"):
        f[c] = cust[c]
    f["customer_tenure_days"] = (as_of_ts - cust["registration_date"]).dt.days

    # --- subscription (current segment = latest row; status/cancellation NOT used)
    current = subs.groupby("customer_id").tail(1).set_index("customer_id")
    f["current_plan"] = current["plan_id"].map(plans["plan_name"])
    f["monthly_price"] = current["monthly_price"].astype(float)
    f["auto_renew"] = current["auto_renew"].astype(float)
    f["plan_changes"] = subs.groupby("customer_id").size().reindex(f.index).fillna(1) - 1

    # --- viewing / engagement
    v = view[view["viewing_date"] <= as_of_ts].copy()
    v["days_ago"] = (as_of_ts - v["viewing_date"]).dt.days
    v["genre"] = v["content_id"].map(content["genre"])
    g = v.groupby("customer_id")
    f["total_sessions"] = g.size()
    f["total_watch_minutes"] = g["watch_duration_minutes"].sum()
    f["avg_watch_time_per_session"] = g["watch_duration_minutes"].mean()
    f["avg_session_minutes"] = g["session_duration_minutes"].mean()
    f["avg_completion_pct"] = g["completion_percentage"].mean()
    f["days_since_last_activity"] = g["days_ago"].min()
    f["distinct_devices"] = g["device_type"].nunique()
    f["mobile_share"] = g["device_type"].apply(lambda s: (s == "Mobile").mean())
    f["distinct_genres"] = g["genre"].nunique()
    f["watch_minutes_last_30d"] = v[v["days_ago"] < 30].groupby("customer_id")["watch_duration_minutes"].sum()
    f["watch_minutes_last_90d"] = v[v["days_ago"] < 90].groupby("customer_id")["watch_duration_minutes"].sum()

    monthly = _monthly_minutes(view, as_of_ts, 12).reindex(f.index, fill_value=0)
    arr = monthly.to_numpy(dtype=float)
    f["active_months"] = (arr > 0).sum(axis=1)
    f["login_frequency"] = f["total_sessions"] / f["active_months"].replace(0, np.nan)   # sessions per active month
    f["monthly_watch_time_trend"] = [_slope(r[-6:]) for r in arr]                      # minutes/month, last 6 months
    recent, prior = arr[:, -3:].sum(axis=1), arr[:, -6:-3].sum(axis=1)
    f["recent_vs_prior_ratio"] = (recent + 30) / (prior + 30)                            # smoothed 3m vs prior 3m
    f["consecutive_decline_months"] = [_decline_streak(r) for r in arr]

    zero_fill = ["total_sessions", "total_watch_minutes", "watch_minutes_last_30d", "watch_minutes_last_90d",
                 "distinct_devices", "distinct_genres"]
    f[zero_fill] = f[zero_fill].fillna(0)
    f["days_since_last_activity"] = f["days_since_last_activity"].fillna(365)

    # --- support
    tk = tix.copy()
    gt = tk.groupby("customer_id")
    f["support_ticket_count"] = gt.size()
    f["open_ticket_count"] = tk[tk["ticket_status"].isin(["Pending", "Escalated"])].groupby("customer_id").size()
    f["billing_ticket_count"] = tk[tk["issue_category"] == "Billing & Payments"].groupby("customer_id").size()
    f["avg_customer_satisfaction"] = gt["customer_satisfaction_score"].mean()
    f["low_csat_tickets"] = tk[tk["customer_satisfaction_score"] <= 2].groupby("customer_id").size()
    f["avg_resolution_hours"] = gt["resolution_time_hours"].mean()
    f[["support_ticket_count", "open_ticket_count", "billing_ticket_count", "low_csat_tickets"]] = \
        f[["support_ticket_count", "open_ticket_count", "billing_ticket_count", "low_csat_tickets"]].fillna(0)

    # --- billing
    p = pays[pays["payment_date"] <= as_of_ts]
    gp = p.groupby("customer_id")
    failed = p["payment_status"] == "Failed"
    f["failed_payment_count"] = p[failed].groupby("customer_id").size()
    f["failed_payment_count"] = f["failed_payment_count"].fillna(0)
    f["failed_payment_rate"] = f["failed_payment_count"] / gp.size().reindex(f.index)
    f["failed_payments_last_90d"] = p[failed & (p["payment_date"] > as_of_ts - pd.Timedelta(days=90))] \
        .groupby("customer_id").size().reindex(f.index).fillna(0)
    f["last_payment_method"] = p.sort_values("payment_date").groupby("customer_id")["payment_method"].last()
    f["customer_lifetime_value"] = p[~failed].groupby("customer_id")["amount"].sum().reindex(f.index).fillna(0)

    # --- feedback (validated sentiment)
    gf = fb.groupby("customer_id")
    f["feedback_count"] = gf.size().reindex(f.index).fillna(0)
    f["avg_feedback_rating"] = gf["rating"].mean()
    f["negative_feedback_count"] = fb[fb["sentiment_validated"] == "Negative"].groupby("customer_id").size() \
        .reindex(f.index).fillna(0)

    # --- composite engagement score (0-100): recency + frequency + depth,
    #     each turned into a percentile rank so units don't dominate.
    rec = 1 - f["days_since_last_activity"].rank(pct=True)
    freq = f["total_sessions"].rank(pct=True)
    depth = (f["avg_completion_pct"].fillna(0) * f["avg_watch_time_per_session"].fillna(0)).rank(pct=True)
    f["engagement_score"] = (100 * (0.4 * rec + 0.3 * freq + 0.3 * depth)).round(1)

    # --- label
    f["churned"] = t["churn_labels"].set_index("customer_id")["churned"].reindex(f.index).astype(int)

    for c in CATEGORICAL_FEATURES:
        f[c] = f[c].fillna("Unknown").astype(str)
    out = f.reset_index()
    return out[ID_AND_TARGETS[:1] + NUMERIC_FEATURES + CATEGORICAL_FEATURES + ID_AND_TARGETS[1:]]


def feature_columns() -> tuple[list[str], list[str]]:
    """Model inputs. CLV is not an input of the churn model on purpose (it is
    mostly tenure x price, which are already present)."""
    assert not (set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES)) & LEAKY_COLUMNS
    return list(NUMERIC_FEATURES), list(CATEGORICAL_FEATURES)


def save_features(df: pd.DataFrame) -> None:
    df.to_csv(config.PROCESSED_DIR / "customer_features.csv", index=False)


def load_features() -> pd.DataFrame:
    return pd.read_csv(config.PROCESSED_DIR / "customer_features.csv")


if __name__ == "__main__":
    from src.data_processing.cleaning import load_processed

    feats = build_customer_features(load_processed())
    save_features(feats)
    print(feats.shape)
    print(feats.describe().T.round(2).to_string())
