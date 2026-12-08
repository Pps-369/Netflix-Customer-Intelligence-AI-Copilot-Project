"""End-to-end pipeline: raw CSV -> clean -> database -> features -> models -> scores -> RAG index.

    python -m src.pipeline              # everything
    python -m src.pipeline --skip-train # rebuild data/DB/index, reuse saved models

Re-running is safe: every step overwrites its own outputs.
"""
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from src import config
from src.data_processing import cleaning
from src.database.connection import get_db
from src.features.build_features import build_customer_features, load_features, save_features
from src.models import churn, clv, retention, segmentation
from src.models.common import load_artifact

warnings.filterwarnings("ignore", category=UserWarning)


def health_scores(f: pd.DataFrame) -> pd.Series:
    """Same 0-100 formula as SQL question 37 (higher = healthier)."""
    recency = 1 - f["days_since_last_activity"].clip(upper=365) / 365
    payment = 1 - f["failed_payment_rate"].fillna(0)
    csat = ((f["avg_customer_satisfaction"] - 1) / 4).fillna(0.5)
    tenure = f["customer_tenure_days"].clip(upper=1825) / 1825
    plan = f["current_plan"].map({"Premium": 1.0, "Standard": 0.6}).fillna(0.3)
    return (100 * (0.30 * recency + 0.25 * payment + 0.20 * csat + 0.15 * tenure + 0.10 * plan)).round(1)


def score_customers(features: pd.DataFrame, churn_art: dict, seg_art: dict, clv_art: dict) -> pd.DataFrame:
    p = churn.predict_proba(churn_art, features)
    scores = pd.DataFrame({"customer_id": features["customer_id"], "churn_probability": p.round(4)})
    scores["risk_tier"] = churn.risk_tier(p, churn_art)
    seg = segmentation.assign_segments(seg_art, features)
    scores = scores.merge(seg, on="customer_id")
    scores["clv_actual"] = features["customer_lifetime_value"].round(2).values
    scores["clv_predicted"] = clv.predict_clv(clv_art, features).round(2)
    annual = features["monthly_price"].values * 12
    scores["expected_revenue_12m"] = (annual * (1 - p)).round(2)
    scores["revenue_at_risk_12m"] = (annual * p).round(2)
    scores["health_score"] = health_scores(features).values
    merged = features.merge(scores, on="customer_id")
    merged["value_tier"] = retention.value_tiers(merged["clv_predicted"], merged["monthly_price"]).values
    recs = retention.recommend_all(merged)
    scores = scores.merge(recs[["customer_id", "recommended_action"]], on="customer_id")
    # churned customers are no longer reachable for retention
    churned = features.set_index("customer_id")["churned"].reindex(scores["customer_id"]).values == 1
    scores.loc[churned, "recommended_action"] = "Win-back (already churned)"
    return scores


def run(skip_train: bool = False, verbose: bool = True) -> dict:
    t0 = time.perf_counter()
    say = print if verbose else (lambda *a, **k: None)

    say("1/6 Cleaning raw data ...")
    tables, log = cleaning.clean_all()
    cleaning.save_processed(tables, log)
    tables = cleaning.load_processed()

    say("2/6 Loading database ...")
    from database.load_data import load as load_db
    db = get_db()
    load_db(db, verbose=verbose)

    say("3/6 Building customer features ...")
    feats = build_customer_features(tables)
    save_features(feats)

    if skip_train:
        say("4/6 Loading saved models ...")
        churn_art, seg_art, clv_art = (load_artifact("churn_model"), load_artifact("segmentation_model"),
                                       load_artifact("clv_model"))
    else:
        say("4/6 Training models ...")
        say(" Churn classification:")
        churn_art = churn.train_churn_model(feats, verbose=verbose)
        say(" Segmentation:")
        seg_art = segmentation.train_segmentation(feats, verbose=verbose)
        say(" Customer lifetime value:")
        clv_art = clv.train_clv_model(feats, verbose=verbose)
        say(" Leakage audit:")
        from src.models.common import save_json
        from src.models.leakage_audit import run_audit
        audit = run_audit(tables)
        save_json(audit.round(4).to_dict(orient="records"), "leakage_audit")
        for r in audit.itertuples():
            say(f"   {r.framing:30s} CV ROC-AUC {r.cv_roc_auc:.3f}")

    say("5/6 Scoring customers ...")
    scores = score_customers(feats, churn_art, seg_art, clv_art)
    scores.to_csv(config.PROCESSED_DIR / "customer_scores.csv", index=False)
    cols = ["customer_id", "churn_probability", "risk_tier", "segment_id", "segment_name", "clv_actual",
            "clv_predicted", "expected_revenue_12m", "revenue_at_risk_12m", "health_score", "recommended_action"]
    db.replace_rows("customer_scores", scores[cols])
    active = feats["churned"] == 0
    say(f"   active customers by risk tier: {scores[active.values]['risk_tier'].value_counts().to_dict()}")

    say("6/6 Building the support/feedback search index ...")
    from src.llm.rag import build_index
    n = build_index(tables)
    say(f"   indexed {n:,} ticket and feedback records")

    say(f"Done in {time.perf_counter() - t0:,.0f}s. Start the app with:  streamlit run app/dashboard.py")
    return {"features": feats, "scores": scores}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-train", action="store_true", help="reuse saved models")
    args = ap.parse_args()
    run(skip_train=args.skip_train)
