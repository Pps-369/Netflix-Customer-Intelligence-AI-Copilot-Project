"""Create the schema and load the cleaned tables.

Usage (from the project root):

    python -m database.load_data                 # SQLite at data/netflix.db
    DATABASE_URL=postgresql://user:pass@localhost:5432/netflix python -m database.load_data

The cleaned CSVs in data/processed/ are created first if they are missing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data_processing import cleaning  # noqa: E402
from src.database.connection import TABLE_ORDER, Database, get_db  # noqa: E402

SCHEMA = Path(__file__).with_name("schema.sql")

# Column order per table, matching schema.sql
COLUMNS = {
    "customers": ["customer_id", "first_name", "last_name", "age", "gender", "country", "state_or_region", "city",
                  "registration_date", "acquisition_channel", "customer_segment", "preferred_language"],
    "subscription_plans": ["plan_id", "plan_name", "monthly_price", "video_quality", "max_devices", "advertisements"],
    "subscriptions": ["subscription_id", "customer_id", "plan_id", "subscription_start_date", "subscription_end_date",
                      "subscription_status", "auto_renew", "cancellation_date", "cancellation_reason", "monthly_price",
                      "price_differs_from_plan"],
    "content": ["content_id", "title", "content_type", "genre", "release_year", "duration_minutes", "content_language",
                "production_country", "maturity_rating"],
    "viewing_activity": ["viewing_id", "customer_id", "content_id", "viewing_date", "watch_duration_minutes",
                         "completion_percentage", "device_type", "login_location", "session_duration_minutes",
                         "watch_outlier", "completion_imputed"],
    "payments": ["payment_id", "customer_id", "payment_date", "amount", "payment_method", "payment_status",
                 "failed_payment_reason", "amount_raw", "subscription_id", "after_cancellation", "amount_flag"],
    "support_tickets": ["ticket_id", "customer_id", "ticket_date", "issue_category", "issue_subcategory", "priority",
                        "ticket_status", "resolution_time_hours", "customer_satisfaction_score", "ticket_description",
                        "support_agent_id", "ticket_date_invalid"],
    "customer_feedback": ["feedback_id", "customer_id", "feedback_date", "rating", "feedback_text", "sentiment_label",
                          "sentiment_validated", "sentiment_label_mismatch"],
    "churn_labels": ["customer_id", "churned", "churn_date", "churn_reason"],
}


INTEGER_COLUMNS = {"age", "max_devices", "release_year", "duration_minutes", "watch_duration_minutes",
                   "session_duration_minutes", "customer_satisfaction_score", "rating"}


def ensure_processed() -> dict[str, pd.DataFrame]:
    if not (config.PROCESSED_DIR / "customers.csv").exists():
        tables, log = cleaning.clean_all()
        cleaning.save_processed(tables, log)
    return cleaning.load_processed()


def load(db: Database | None = None, verbose: bool = True) -> dict[str, int]:
    db = db or get_db()
    tables = ensure_processed()
    db.execute_script(SCHEMA.read_text(encoding="utf-8"))
    counts = {}
    for name in TABLE_ORDER:
        if name not in COLUMNS:
            continue
        df = tables[name][COLUMNS[name]].copy()
        for c in INTEGER_COLUMNS & set(df.columns):      # 25.0 -> 25 for SMALLINT columns
            df[c] = df[c].round().astype("Int64")
        counts[name] = db.load_table(name, df)
        if verbose:
            print(f"  loaded {name:20s} {counts[name]:>8,} rows")
    scores_csv = config.PROCESSED_DIR / "customer_scores.csv"
    if scores_csv.exists():  # keep model scores when only the database is rebuilt
        cols = ["customer_id", "churn_probability", "risk_tier", "segment_id", "segment_name", "clv_actual",
                "clv_predicted", "expected_revenue_12m", "revenue_at_risk_12m", "health_score", "recommended_action"]
        counts["customer_scores"] = db.load_table("customer_scores", pd.read_csv(scores_csv)[cols])
        if verbose:
            print(f"  loaded {'customer_scores':20s} {counts['customer_scores']:>8,} rows (from the last model run)")
    if verbose:
        print(f"Database ready: {db.describe()}")
    return counts


if __name__ == "__main__":
    load()
