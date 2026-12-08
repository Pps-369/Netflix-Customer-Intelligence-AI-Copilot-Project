"""Core tests: cleaning, SQL guard, semantic layer, models, grounding.

Run with `pytest` or `python -m unittest discover tests`.
Requires `python -m src.pipeline` to have been run once (it builds the DB and models).
"""
from __future__ import annotations

import unittest
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from src import config  # noqa: E402
from src.data_processing import cleaning  # noqa: E402
from src.database.connection import Database, set_db, to_bool  # noqa: E402
from src.llm.grounding import ungrounded_numbers  # noqa: E402
from src.llm.semantic import parse_question, question_to_sql  # noqa: E402
from src.llm.sql_guard import apply_row_limit, validate_sql  # noqa: E402


def sqlite_db() -> Database:
    db = Database(url="")
    set_db(db)
    return db


class TestCleaning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = cleaning.load_processed()
        cls.log = pd.read_csv(config.PROCESSED_DIR / "data_quality_log.csv")

    def test_country_canonicalisation(self):
        for raw, want in [("INDIA", "India"), ("Bharat", "India"), ("IN", "India"), ("U.S.A", "United States"),
                          ("us", "United States"), ("Britain", "United Kingdom"), ("S. Korea", "South Korea"),
                          ("uae", "United Arab Emirates"), ("ZA", "South Africa")]:
            self.assertEqual(cleaning.canonical_country(raw), want, raw)
        allowed = set(cleaning.CANONICAL_COUNTRIES) | {"Unknown"}
        self.assertTrue(set(self.t["customers"]["country"]) <= allowed)
        self.assertTrue(set(self.t["viewing_activity"]["login_location"]) <= allowed)

    def test_device_canonicalisation(self):
        for raw, want in [("smart tv", "Smart TV"), ("TV", "Smart TV"), ("Phone", "Mobile"), ("iPad", "Tablet"),
                          ("PC", "Laptop"), ("PlayStation/Xbox", "Gaming Console")]:
            self.assertEqual(cleaning.canonical_device(raw), want, raw)
        self.assertTrue(set(self.t["viewing_activity"]["device_type"]) <= set(cleaning.CANONICAL_DEVICES) | {"Unknown"})

    def test_customers_deduplicated(self):
        self.assertEqual(len(self.t["customers"]), 8000)
        self.assertTrue(self.t["customers"]["customer_id"].is_unique)

    def test_age_outliers_removed(self):
        a = self.t["customers"]["age"].dropna()
        self.assertTrue(a.between(cleaning.AGE_MIN, cleaning.AGE_MAX).all())

    def test_watch_outliers_capped(self):
        self.assertLessEqual(self.t["viewing_activity"]["watch_duration_minutes"].max(), cleaning.WATCH_CAP_MINUTES)

    def test_payments_reconciled(self):
        p = self.t["payments"]
        self.assertEqual(p["subscription_id"].notna().mean(), 1.0)
        s = self.t["subscriptions"].set_index("subscription_id")
        joined = p.join(s[["customer_id", "subscription_start_date"]], on="subscription_id", rsuffix="_sub")
        self.assertTrue((joined["customer_id"] == joined["customer_id_sub"]).all())
        self.assertTrue((joined["payment_date"] >= joined["subscription_start_date"]).all())

    def test_invalid_ticket_dates_flagged(self):
        tk = self.t["support_tickets"]
        self.assertEqual(int(tk["ticket_date_invalid"].sum()), 61)
        self.assertTrue(tk.loc[tk["ticket_date_invalid"], "ticket_date"].isna().all())

    def test_quality_log_covers_checklist(self):
        issues = " ".join(self.log["issue"]).lower()
        for word in ("duplicate", "country", "device", "missing", "invalid ticket_date", "watch_duration",
                     "subscription_id", "amount", "sentiment"):
            self.assertIn(word, issues)


class TestSQLGuard(unittest.TestCase):
    def test_business_questions_pass(self):
        from database.run_business_questions import parse_questions
        qs = parse_questions()
        self.assertEqual(len(qs), 37)
        for q in qs:
            self.assertTrue(validate_sql(q.sql).ok, f"Q{q.number}: {validate_sql(q.sql).message}")

    def test_writes_and_tricks_blocked(self):
        attacks = [
            "DELETE FROM customers", "UPDATE payments SET amount = 0", "DROP TABLE churn_labels",
            "ALTER TABLE customers ADD x INT", "TRUNCATE payments", "INSERT INTO customers VALUES (1)",
            "SELECT 1; DROP TABLE customers", "WITH x AS (DELETE FROM customers RETURNING *) SELECT * FROM x",
            "SELECT * INTO copy FROM customers", "SELECT pg_sleep(30)", "SELECT * FROM pg_shadow",
            "SELECT * FROM sqlite_master", "SELECT password FROM customers", "ATTACH DATABASE 'x' AS y",
            "PRAGMA table_info(customers)", "CREATE TABLE t AS SELECT 1",
        ]
        for a in attacks:
            self.assertFalse(validate_sql(a).ok, a)

    def test_text_in_strings_and_comments_ok(self):
        self.assertTrue(validate_sql("SELECT 'drop table x' AS note FROM customers").ok)
        self.assertTrue(validate_sql("SELECT country FROM customers -- DELETE everything").ok)

    def test_unknown_column_rejected(self):
        r = validate_sql("SELECT c.salary FROM customers c")
        self.assertFalse(r.ok)
        self.assertIn("salary", r.message)

    def test_row_limit_wrapper_runs(self):
        db = sqlite_db()
        df = db.query(apply_row_limit("SELECT customer_id FROM customers ORDER BY customer_id;", 7))
        self.assertEqual(len(df), 7)

    def test_timeout(self):
        from src.database.connection import QueryTimeout
        db = sqlite_db()
        slow = "SELECT COUNT(*) FROM payments a JOIN payments b ON a.amount > b.amount"
        with self.assertRaises(QueryTimeout):
            db.query(slow, timeout_s=0.5)


class TestSemanticLayer(unittest.TestCase):
    def setUp(self):
        self.db = sqlite_db()

    def run_q(self, q):
        sql, desc, notes = question_to_sql(q, self.db.dialect)
        self.assertTrue(validate_sql(sql).ok, sql)
        return self.db.query(sql)

    def test_overall_churn_rate(self):
        df = self.run_q("What is our churn rate?")
        self.assertAlmostEqual(float(df.iloc[0]["churn_rate_pct"]), 24.89, places=2)

    def test_breakdowns(self):
        self.assertEqual(len(self.run_q("churn rate by plan")), 3)
        self.assertEqual(len(self.run_q("top 10 most watched titles")), 10)
        self.assertIn("issue_category", self.run_q("average CSAT by issue category").columns)
        self.assertEqual(self.run_q("revenue by month").columns[0], "month")

    def test_filters(self):
        it = parse_question("churn reasons in India for the Basic plan")
        self.assertEqual(it.filters.get("country"), "India")
        self.assertEqual(it.filters.get("plan"), "Basic")
        df = self.run_q("list high risk customers in Germany")
        self.assertTrue((df["country"] == "Germany").all())

    def test_no_match(self):
        self.assertIsNone(question_to_sql("what's the weather in Paris", self.db.dialect))


class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.models.common import load_artifact
        cls.churn = load_artifact("churn_model")
        cls.seg = load_artifact("segmentation_model")
        cls.clv = load_artifact("clv_model")
        cls.feats = pd.read_csv(config.PROCESSED_DIR / "customer_features.csv")
        cls.scores = pd.read_csv(config.PROCESSED_DIR / "customer_scores.csv")

    def test_no_leaky_features(self):
        from src.features.build_features import LEAKY_COLUMNS
        used = set(self.churn["numeric"]) | set(self.churn["categorical"])
        self.assertFalse(used & LEAKY_COLUMNS)

    def test_clv_excludes_payment_features(self):
        from src.models.clv import PAYMENT_DERIVED
        self.assertFalse((set(self.clv["numeric"]) | set(self.clv["categorical"])) & PAYMENT_DERIVED)

    def test_churn_quality(self):
        m = self.churn["test_metrics"]
        self.assertGreater(m["roc_auc"], 0.60)        # well above random (0.5) on held-out data
        self.assertGreater(m["pr_auc"], self.churn["base_rate"])
        self.assertTrue(0 < self.churn["threshold"] < 1)

    def test_scores_are_out_of_fold(self):
        from src.models.churn import predict_proba
        sample = self.feats.sample(200, random_state=0)
        p = predict_proba(self.churn, sample)
        stored = self.scores.set_index("customer_id").loc[sample["customer_id"], "churn_probability"].to_numpy()
        np.testing.assert_allclose(p, stored, atol=1e-3)
        self.assertEqual(len(self.churn["fold_of"]), len(self.feats))

    def test_risk_tiers(self):
        s = self.scores
        hi = s[s["risk_tier"] == "High"]["churn_probability"]
        lo = s[s["risk_tier"] == "Low"]["churn_probability"]
        self.assertGreater(hi.min(), lo.max())

    def test_segments(self):
        self.assertTrue(3 <= self.seg["k"] <= 6)
        names = [n for n, _ in self.seg["names"].values()]
        self.assertEqual(len(names), len(set(names)))

    def test_clv(self):
        self.assertGreater(self.clv["test_metrics"]["r2"], 0.8)
        self.assertLess(self.clv["test_metrics"]["rmse"], self.clv["baseline"]["rmse"])

    def test_explanations(self):
        from src.models.explain import explain_customer, explain_groups
        row = self.feats[self.feats["customer_id"] == "CUST000625"]
        g = explain_groups(self.churn, row)
        self.assertEqual(g.iloc[0]["group"], "Viewing engagement")   # dormant customer: viewing drives the risk
        self.assertGreater(g.iloc[0]["impact"], 0)
        self.assertEqual(len(explain_customer(self.churn, row)), 8)


class TestGrounding(unittest.TestCase):
    def test_numbers_checked(self):
        ev = [pd.DataFrame({"churn_rate_pct": [24.89, 26.31], "customers": [8000, 3368]})]
        self.assertEqual(ungrounded_numbers("Churn is 24.89% (about 25%) across 8,000 customers.", ev), [])
        self.assertEqual(ungrounded_numbers("Basic churn is 26.3%.", ev), [])
        self.assertEqual(ungrounded_numbers("Churn rose to 31.5% in March.", ev), ["31.5%"])

    def test_to_bool(self):
        for v, want in [(True, True), (0, False), ("t", True), ("f", False), ("false", False), (1.0, True)]:
            self.assertEqual(to_bool(v), want)


if __name__ == "__main__":
    unittest.main()
