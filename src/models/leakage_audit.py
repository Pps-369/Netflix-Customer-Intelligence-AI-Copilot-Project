"""Leakage audit for the churn model (used in notebooks/04_churn_prediction.ipynb).

Question: should each churner's history be cut at their churn date
("point-in-time" features), the textbook guard against using post-churn data?

The experiment compares three framings with the same small feature set and
the same model:

  A. Snapshot      — all customers observed up to 2026-06-30 (the framing used).
  B. Cut at churn  — churners observed up to their churn date, active customers
                     up to 2026-06-30.
  C. Matched cuts  — like B, but each active customer gets a cut-off date drawn
                     from the churners' churn dates, so both groups are observed
                     over the same calendar.

If B scores far above C, B's extra accuracy comes from *when* customers were
observed (active customers' windows include the May-June 2026 viewing surge),
not from how they behaved — a leak through the calendar.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config

FEATURES = ["sessions", "avg_watch", "recency", "minutes_last_60d", "minutes_60_180d", "trend", "fail_rate",
            "tickets", "csat", "tenure", "plan_price", "auto_renew"]


def point_in_time_features(t: dict[str, pd.DataFrame], cutoff: pd.Series) -> pd.DataFrame:
    """Features using only data on or before each customer's cut-off (last 180 days of viewing)."""
    cut = cutoff.rename("cut")
    v = t["viewing_activity"].merge(cut, left_on="customer_id", right_index=True)
    v = v[v["viewing_date"] <= v["cut"]]
    v["age"] = (v["cut"] - v["viewing_date"]).dt.days
    v = v[v["age"] < 180]
    g = v.groupby("customer_id")
    F = pd.DataFrame(index=cutoff.index)
    F["sessions"] = g.size()
    F["avg_watch"] = g["watch_duration_minutes"].mean()
    F["recency"] = g["age"].min()
    F["minutes_last_60d"] = v[v["age"] < 60].groupby("customer_id")["watch_duration_minutes"].sum()
    F["minutes_60_180d"] = v[v["age"] >= 60].groupby("customer_id")["watch_duration_minutes"].sum()
    F[["sessions", "minutes_last_60d", "minutes_60_180d"]] = F[["sessions", "minutes_last_60d", "minutes_60_180d"]].fillna(0)
    F["trend"] = (F["minutes_last_60d"] / 2 + 1) / (F["minutes_60_180d"] / 4 + 1)
    p = t["payments"].merge(cut, left_on="customer_id", right_index=True)
    p = p[p["payment_date"] <= p["cut"]]
    F["fail_rate"] = p.groupby("customer_id")["payment_status"].apply(lambda s: (s == "Failed").mean())
    tk = t["support_tickets"].merge(cut, left_on="customer_id", right_index=True)
    tk = tk[(tk["ticket_date"] <= tk["cut"]) | tk["ticket_date"].isna()]
    F["tickets"] = tk.groupby("customer_id").size().reindex(F.index).fillna(0)
    F["csat"] = tk.groupby("customer_id")["customer_satisfaction_score"].mean()
    reg = t["customers"].set_index("customer_id")["registration_date"]
    F["tenure"] = (cutoff - reg.reindex(cutoff.index)).dt.days
    last = t["subscriptions"].sort_values("subscription_start_date").groupby("customer_id").tail(1).set_index("customer_id")
    F["plan_price"] = last["monthly_price"].reindex(F.index)
    F["auto_renew"] = last["auto_renew"].reindex(F.index).astype(float)
    return F[FEATURES]


def run_audit(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    churn = t["churn_labels"].set_index("customer_id")
    y = churn["churned"].astype(int)
    end = pd.Timestamp(config.AS_OF_DATE)
    rng = np.random.default_rng(config.RANDOM_SEED)
    cut_a = pd.Series(end, index=churn.index)
    cut_b = churn["churn_date"].where(churn["churned"], end) - pd.Timedelta(days=1)
    cut_c = cut_b.copy()
    active = ~churn["churned"]
    cut_c[active] = pd.to_datetime(rng.choice(churn["churn_date"].dropna().to_numpy(), active.sum())) - pd.Timedelta(days=1)
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(max_iter=2000, class_weight="balanced"))
    cv = StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_SEED)
    rows = []
    for name, cut in [("A. Snapshot (used)", cut_a), ("B. Cut at churn date", cut_b),
                      ("C. Matched calendar cut-offs", cut_c)]:
        X = point_in_time_features(t, cut)
        auc = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
        rows.append({"framing": name, "cv_roc_auc": auc.mean(), "std": auc.std(),
                     "churner_minutes_last_60d": X.loc[y == 1, "minutes_last_60d"].mean(),
                     "active_minutes_last_60d": X.loc[y == 0, "minutes_last_60d"].mean()})
    return pd.DataFrame(rows)
